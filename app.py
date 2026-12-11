from __future__ import annotations

from io import BytesIO

import pandas as pd
import plotly.express as px
import requests
import streamlit as st
from datasets import Dataset
from PIL import Image

from src.alert_system import clear_alerts, create_alert, load_alerts
from src.lulc_analyzer import (
    DATASET_ID,
    LAND_COVER_META,
    MODEL_ID,
    SentinelLULCAnalyzer,
    compute_dataset_eda,
    load_eurosat_split,
    normalize_label,
)


# Конфигурация страницы должна вызываться первой командой Streamlit
st.set_page_config(
    page_title="Sentinel EcoMonitor — Мониторинг землепользования",
    page_icon="🛰️",
    layout="wide",
)


@st.cache_resource(show_spinner="Загрузка открытого датасета EuroSAT (Sentinel-2)...")
def get_eurosat_test() -> Dataset:
    """Кэширует тестовый сплит датасета EuroSAT в памяти приложения."""
    return load_eurosat_split(split="test")


@st.cache_resource(show_spinner="Загрузка предобученной модели Vision Transformer...")
def get_lulc_analyzer() -> SentinelLULCAnalyzer:
    """Кэширует предобученную модель ViT, чтобы не скачивать веса повторно."""
    return SentinelLULCAnalyzer()


def main() -> None:
    """Главная функция веб-интерфейса прототипа."""
    st.title("🛰️ Мониторинг антропогенной нагрузки по спутниковым снимкам Sentinel-2")
    st.markdown(
        f"Прототип анализирует реальные спутниковые данные **EuroSAT** (`{DATASET_ID}`) "
        f"с помощью готовой предобученной нейросети **`{MODEL_ID}`** (без дообучения с нуля) "
        f"и оценивает уровень техногенного воздействия на экосистему."
    )

    # Боковая панель с настройками порогов и справочником категорий риска
    with st.sidebar:
        st.header("⚙️ Параметры мониторинга")
        sample_size = st.slider(
            "Размер исследуемой выборки снимков",
            min_value=20,
            max_value=300,
            value=80,
            step=20,
            help="Количество снимков Sentinel-2 для пакетного мониторинга и замера точности.",
        )
        alert_conf_threshold = st.slider(
            "Порог уверенности для тревоги (%)",
            min_value=50,
            max_value=99,
            value=75,
            step=5,
            help="Если модель с высокой уверенностью обнаружила промзону/магистраль/застройку, создаётся инцидент.",
        )

        st.divider()
        st.subheader("🧭 Шкала экологического риска")
        st.markdown(
            "- 🟢 **Природная экосистема:** леса, реки, озёра, естественные луга.\n"
            "- 🟡 **Сельхоз-нагрузка:** пашни, пастбища, многолетние посадки.\n"
            "- 🔴 **Техногенная нагрузка:** промзоны, автомагистрали, жилая застройка."
        )

    test_ds = get_eurosat_test()

    tab_eda, tab_single, tab_batch, tab_alerts = st.tabs(
        [
            "📊 Анализ датасета (EDA)",
            "🔍 Проверка снимка",
            "🗺️ Мониторинг сектора и метрики ML",
            "🚨 Журнал инцидентов",
        ]
    )

    # =========================================================================
    # ВКЛАДКА 1: EDA ОТКРЫТОГО ДАТАСЕТА EUROSAT
    # =========================================================================
    with tab_eda:
        st.subheader(f"Разведочный анализ открытых данных Sentinel-2 (`{DATASET_ID}`, split=test)")
        eda_df = compute_dataset_eda(test_ds)

        c1, c2, c3 = st.columns(3)
        c1.metric("Снимков в тестовой выборке", len(test_ds))
        c2.metric("Классов земного покрова", eda_df["class_en"].nunique())
        c3.metric("Разрешение снимка", "64×64 px (10 м/пиксель)")

        col_chart1, col_chart2 = st.columns(2)
        with col_chart1:
            fig_classes = px.bar(
                eda_df,
                x="count",
                y="class_ru",
                color="eco_group",
                orientation="h",
                color_discrete_map={
                    "Природная экосистема": "#2A9D8F",
                    "Сельхоз-нагрузка": "#E9C46A",
                    "Техногенная нагрузка": "#E63946",
                },
                labels={
                    "count": "Количество снимков",
                    "class_ru": "Тип ландшафта",
                    "eco_group": "Группа",
                },
                title="Распределение снимков по 10 классам EuroSAT",
            )
            fig_classes.update_layout(yaxis={"categoryorder": "total ascending"})
            st.plotly_chart(fig_classes)

        with col_chart2:
            group_df = eda_df.groupby("eco_group", as_index=False)["count"].sum()
            fig_groups = px.pie(
                group_df,
                values="count",
                names="eco_group",
                color="eco_group",
                color_discrete_map={
                    "Природная экосистема": "#2A9D8F",
                    "Сельхоз-нагрузка": "#E9C46A",
                    "Техногенная нагрузка": "#E63946",
                },
                title="Соотношение природных, аграрных и техногенных зон",
            )
            st.plotly_chart(fig_groups)

        st.dataframe(eda_df)

    # =========================================================================
    # ВКЛАДКА 2: ПРОВЕРКА КОНКРЕТНОГО СПУТНИКОВОГО СНИМКА
    # =========================================================================
    with tab_single:
        st.subheader("Классификация отдельного спутникового участка")
        source_mode = st.radio(
            "Откуда взять снимок:",
            options=["Из открытого датасета EuroSAT", "Загрузить свой файл (JPG/PNG)", "По URL"],
            horizontal=True,
        )

        selected_img: Image.Image | None = None
        true_class_ru: str | None = None

        if source_mode == "Из открытого датасета EuroSAT":
            img_idx = st.number_input(
                "Выберите индекс снимка в тестовой выборке",
                min_value=0,
                max_value=len(test_ds) - 1,
                value=15,
                step=1,
            )
            row = test_ds[int(img_idx)]
            selected_img = row["image"]
            true_en = normalize_label(test_ds.features["label"].int2str(row["label"]))
            true_class_ru = LAND_COVER_META[true_en].ru_name
        elif source_mode == "Загрузить свой файл (JPG/PNG)":
            uploaded = st.file_uploader("Загрузите спутниковый снимок", type=["jpg", "jpeg", "png"])
            if uploaded is not None:
                selected_img = Image.open(uploaded)
        else:
            url = st.text_input("Прямая ссылка на снимок")
            if url:
                try:
                    resp = requests.get(url, timeout=10)
                    resp.raise_for_status()
                    selected_img = Image.open(BytesIO(resp.content))
                except Exception as exc:
                    st.error(f"Ошибка загрузки изображения: {exc}")

        if selected_img is not None:
            col_left, col_right = st.columns([1, 1.4])
            with col_left:
                # Увеличиваем превью для наглядности (снимки Sentinel-2 в EuroSAT имеют размер 64x64)
                st.image(selected_img, caption="Спутниковый участок Sentinel-2", width=280)
                if true_class_ru:
                    st.info(f"Истинная метка в датасете: **{true_class_ru}**")

            with col_right:
                if st.button("🚀 Классифицировать участок (ViT)", type="primary"):
                    analyzer = get_lulc_analyzer()
                    with st.spinner("Модель анализирует снимок..."):
                        res = analyzer.predict_single(selected_img)

                    conf_pct = round(float(res["top_score"]) * 100, 2)
                    m_col1, m_col2 = st.columns(2)
                    m_col1.metric(
                        "Определённый ландшафт",
                        str(res["top_class_ru"]),
                        f"Уверенность: {conf_pct}%",
                    )
                    m_col2.metric("Экологическая категория", str(res["eco_group"]))

                    if res["risk_level"] == "CRITICAL" and conf_pct >= alert_conf_threshold:
                        msg = (
                            f"Обнаружен объект техногенной нагрузки «{res['top_class_ru']}» "
                            f"с уверенностью {conf_pct}%."
                        )
                        st.error(f"🚨 КРИТИЧЕСКАЯ НАГРУЗКА: {msg}")
                        create_alert(
                            source="Спутниковый снимок (ViT)",
                            category=str(res["top_class_ru"]),
                            severity="CRITICAL",
                            message=msg,
                        )
                    elif res["risk_level"] == "WARNING":
                        st.warning("⚠️ Сельскохозяйственное использование земли (умеренное воздействие).")
                    else:
                        st.success("✅ Природная экосистема без признаков техногенной застройки.")

                    pred_df = pd.DataFrame(res["predictions"])
                    fig_bar = px.bar(
                        pred_df.head(5),
                        x="confidence_pct",
                        y="class_ru",
                        orientation="h",
                        color="risk_level",
                        color_discrete_map={
                            "NORMAL": "#2A9D8F",
                            "WARNING": "#E9C46A",
                            "CRITICAL": "#E63946",
                        },
                        labels={"confidence_pct": "Вероятность, %", "class_ru": "Класс"},
                        title="Топ-5 вероятных классов по версии модели",
                    )
                    fig_bar.update_layout(yaxis={"categoryorder": "total ascending"})
                    st.plotly_chart(fig_bar)

    # =========================================================================
    # ВКЛАДКА 3: ПАКЕТНЫЙ МОНИТОРИНГ И ЗАМЕР КАЧЕСТВА МОДЕЛИ
    # =========================================================================
    with tab_batch:
        st.subheader("Пакетный прогон выборки Sentinel-2 и замер метрик качества")
        st.caption(
            "Имитация обследования территории: прогоняем N реальных снимков через готовую модель, "
            "сравниваем с разметкой датасета и рассчитываем Индекс антропогенной нагрузки."
        )

        if st.button("🛰️ Запустить мониторинг сектора и оценку модели", type="primary"):
            analyzer = get_lulc_analyzer()
            with st.spinner(f"Классификация {sample_size} спутниковых снимков..."):
                results_df, metrics = analyzer.evaluate_batch(test_ds, num_samples=sample_size)

            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Точность (Accuracy)", f"{metrics['accuracy_pct']}%")
            k2.metric("Macro F1-score", f"{metrics['macro_f1_pct']}%")
            k3.metric("Индекс антропогенной нагрузки", f"{metrics['anthropogenic_pressure_index']} / 100")
            k4.metric("Объектов техноген. риска", str(metrics["critical_zones_count"]))

            # Автоматически фиксируем тревогу при выявлении промышленных объектов
            high_risk_industrial = results_df[
                (results_df["pred_class_en"] == "Industrial")
                & (results_df["confidence_pct"] >= alert_conf_threshold)
            ]
            if not high_risk_industrial.empty:
                alert_msg = (
                    f"В обследованном секторе ({sample_size} снимков) обнаружено "
                    f"{len(high_risk_industrial)} промышленных объектов (Industrial)."
                )
                st.error(f"🚨 {alert_msg}")
                create_alert(
                    source="Пакетный мониторинг сектора",
                    category="Промышленная зона (Industrial)",
                    severity="CRITICAL",
                    message=alert_msg,
                )

            c_left, c_right = st.columns(2)
            with c_left:
                cm_df = pd.DataFrame(
                    metrics["confusion_matrix"],
                    index=metrics["labels_order"],
                    columns=metrics["labels_order"],
                )
                fig_cm = px.imshow(
                    cm_df,
                    text_auto=True,
                    color_continuous_scale="Teal",
                    title="Матрица ошибок (Confusion Matrix) на реальных снимках",
                    labels={"x": "Предсказание модели", "y": "Истинный класс"},
                )
                st.plotly_chart(fig_cm)

            with c_right:
                eco_summary = results_df["eco_group"].value_counts().reset_index()
                eco_summary.columns = ["eco_group", "count"]
                fig_eco = px.pie(
                    eco_summary,
                    values="count",
                    names="eco_group",
                    color="eco_group",
                    color_discrete_map={
                        "Природная экосистема": "#2A9D8F",
                        "Сельхоз-нагрузка": "#E9C46A",
                        "Техногенная нагрузка": "#E63946",
                    },
                    title="Структура антропогенного давления в секторе",
                )
                st.plotly_chart(fig_eco)

            st.markdown("#### Детализация предсказаний по каждому снимку")
            st.dataframe(results_df)

    # =========================================================================
    # ВКЛАДКА 4: ЖУРНАЛ ОПОВЕЩЕНИЙ
    # =========================================================================
    with tab_alerts:
        st.subheader("Автоматизированный журнал выявленных техногенных угроз")
        alerts = load_alerts()
        if alerts:
            st.dataframe(pd.DataFrame(alerts))
            if st.button("🗑️ Очистить журнал"):
                clear_alerts()
                st.rerun()
        else:
            st.info("Критических инцидентов пока не зарегистрировано.")


if __name__ == "__main__":
    main()