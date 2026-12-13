import os
import re
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from threading import Lock

import numpy as np
import streamlit as st

from ab_replay import CACHE, simulate
from online_service import Request, Serving


ROOT = Path(__file__).resolve().parent
WORK = ROOT / "_work" / "streamlit"
REPLAY = ROOT / CACHE
SNAPSHOT = ROOT / "_work" / "serving" / "iteration3.sqlite3"
BUNDLE = ROOT / "_work" / "iteration4"
VERIFIED = ROOT / "iteration5"
GENERATED = WORK / "answers"
FILES = ("answer.csv", "answer_extra.csv")
PROGRESS = re.compile(r"prediction: (\d+) requests")


class Jobs:
    def __init__(self):
        self.lock = Lock()
        self.process = None
        self.kind = None

    def status(self):
        with self.lock:
            return self.kind, self.process.poll() if self.process is not None else None

    def start(self, kind):
        scripts = {
            "ab": ("ab_replay.py", "--output", str(REPLAY)),
            "answers": ("predict_submission.py", "--output-dir", str(GENERATED)),
        }
        with self.lock:
            if self.process is not None and self.process.poll() is None:
                return False
            WORK.mkdir(parents=True, exist_ok=True)
            options = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}
            with self.log_path(kind).open("wb") as log:
                self.process = subprocess.Popen(
                    [sys.executable, "-u", *scripts[kind]], cwd=ROOT,
                    stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                    env={**os.environ, "PYTHONIOENCODING": "utf-8"}, **options,
                )
            self.kind = kind
            return True

    @staticmethod
    def log_path(kind):
        return WORK / f"{kind}.log"

    def recent_log(self, kind):
        try:
            with self.log_path(kind).open("rb") as log:
                log.seek(max(0, os.fstat(log.fileno()).st_size - 4096))
                return log.read().decode("utf-8", errors="replace")
        except FileNotFoundError:
            return ""


@st.cache_resource
def jobs():
    return Jobs()


@st.cache_data(show_spinner=False)
def load_replay(path, mtime_ns):
    with np.load(path, allow_pickle=False) as data:
        return {name: data[name] for name in ("queries", "labelled", "totals", "cutoff_day")}


@st.cache_data(show_spinner=False)
def request_choices(path, mtime_ns):
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        return {row[0]: Request(*row) for row in db.execute(
            "SELECT * FROM trace ORDER BY anchor_ts DESC,request_id"
        )}


@st.cache_resource(show_spinner=False)
def serving(snapshot_mtime, model_mtime, manifest_mtime):
    return Serving(SNAPSHOT, BUNDLE / "model.txt", "lambdarank", BUNDLE / "model-manifest.json")


def launch(kind):
    try:
        if jobs().start(kind):
            st.rerun()
    except OSError as exc:
        st.error(f"Не удалось запустить расчёт. {exc}")


def show_error(kind, result):
    if result:
        st.error("Расчёт завершился с ошибкой. Его можно запустить повторно.")
        with st.expander("Журнал расчёта"):
            st.code(jobs().recent_log(kind) or "Журнал пуст.", language=None)


@st.fragment(run_every="3s")
def running_panel(kind):
    if jobs().status() != (kind, None):
        st.rerun()
    if kind == "ab":
        st.info("Готовятся исторические прогнозы для обеих групп. Это займёт несколько минут.")
    else:
        events = PROGRESS.findall(jobs().recent_log(kind))
        if events:
            count = f"{int(events[-1]):,}".replace(",", " ")
            st.info(f"Обработано запросов: {count}. Новые файлы появятся после проверки.")
        else:
            st.info("Готовится тестовый граф. Генерация займёт несколько минут.")


def ab_panel():
    if not REPLAY.is_file():
        kind, result = jobs().status()
        busy = kind is not None and result is None
        if kind == "ab" and busy:
            running_panel(kind)
        else:
            st.caption("Для первой симуляции нужно рассчитать прогнозы на одном историческом срезе.")
            if kind == "ab":
                show_error(kind, result)
            if st.button("Подготовить данные", disabled=busy, type="primary"):
                launch("ab")
        return

    replay = load_replay(REPLAY, REPLAY.stat().st_mtime_ns)
    day = abs(int(replay["cutoff_day"]))
    st.caption(f"Исторический срез за {day} дн. до теста. Цель — первое сообщение в следующие 24 часа.")
    with st.form("ab_controls", border=False):
        left, right = st.columns(2)
        share = left.slider("Доля группы B, %", 10, 90, 50, 5)
        seed = right.number_input("Seed разбиения", min_value=0, max_value=2**31 - 1, value=42, step=1)
        submitted = st.form_submit_button("Запустить симуляцию", type="primary")
    if submitted:
        st.session_state["ab_settings"] = (share, seed)
    if "ab_settings" not in st.session_state:
        return

    saved_share, saved_seed = st.session_state["ab_settings"]
    (group_a, group_b), ci = simulate(replay["queries"], replay["labelled"], replay["totals"], saved_share, saved_seed)
    labels = ("A · прежняя система", "B · новая система")
    metrics = ("NDCG@10", "Recall@100", "Hit Rate@10")
    rows = []
    for label, group in zip(labels, (group_a, group_b)):
        row = {"Группа": label, "Покупатели": group["buyers"], "Запросы": group["queries"],
               "С метками": group["labelled"]}
        row.update({name: round(float(group["metrics"][i]), 4) if group["metrics"] is not None else None
                    for i, name in enumerate(metrics)})
        rows.append(row)
    st.dataframe(rows, width="stretch", hide_index=True)
    if ci is not None:
        gain = group_b["metrics"][0] - group_a["metrics"][0]
        st.metric("Разница NDCG@10 · B − A", f"{gain:+.4f}")
        st.caption(f"95%-й интервал по покупателям [{ci[0]:+.4f}, {ci[1]:+.4f}]. "
                   f"Доля B {saved_share}%, seed {saved_seed}.")
    st.caption("Покупатель целиком попадает в одну группу. Метрики рассчитаны по запросам с историческими метками.")


def recommendations_panel():
    paths = (SNAPSHOT, BUNDLE / "model.txt", BUNDLE / "model-manifest.json")
    if not all(path.is_file() for path in paths):
        st.warning("Для выдачи по запросу нужен сохранённый снимок и новая модель.")
        return
    choices = request_choices(SNAPSHOT, SNAPSHOT.stat().st_mtime_ns)
    if not choices:
        st.warning("В снимке отсутствуют запросы для примера.")
        return
    key = st.selectbox("Тестовый запрос", tuple(choices))
    if st.button("Получить рекомендации", type="primary"):
        predictor = serving(*(path.stat().st_mtime_ns for path in paths))
        result = predictor.recommend(choices[key])
        st.session_state["recommendation"] = (key, result["item_ids"])
    saved = st.session_state.get("recommendation")
    if saved and saved[0] == key:
        if saved[1]:
            st.dataframe([{"Позиция": i, "ID объявления": str(item)} for i, item in enumerate(saved[1], 1)],
                         width="stretch", hide_index=True)
        else:
            st.info("Для этого запроса нет допустимых объявлений.")


def exports_panel():
    st.subheader("Файлы для сабмита")
    kind, result = jobs().status()
    busy = kind is not None and result is None
    if st.button("Сформировать CSV заново", disabled=busy):
        launch("answers")
    if kind == "answers" and busy:
        running_panel(kind)
    elif kind == "answers":
        show_error(kind, result)
        if result == 0:
            st.success("Новые файлы сформированы и проверены.")

    current = VERIFIED if busy and kind == "answers" else GENERATED
    if not all((current / name).is_file() for name in FILES):
        current = VERIFIED
    if all((current / name).is_file() for name in FILES):
        columns = st.columns(2)
        for column, name in zip(columns, FILES):
            path = current / name
            column.download_button(f"Скачать {name}", data=path.read_bytes, file_name=name,
                                   mime="text/csv", on_click="ignore", key=f"download_{name}", width="stretch")
    else:
        st.caption("Файлы появятся здесь после расчёта и проверки.")


st.set_page_config(page_title="i2i-рекомендации", layout="centered")
st.title("i2i-рекомендации")
ab_tab, recommend_tab = st.tabs(("A/B-симуляция", "Рекомендации"))
with ab_tab:
    ab_panel()
with recommend_tab:
    recommendations_panel()
    exports_panel()
