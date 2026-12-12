from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from kepler_math import (
    MU,
    au_per_year_to_km_per_sec,
    ellipse_outline,
    kepler_trajectory,
)

st.set_page_config(page_title="Задача Кеплера", layout="wide")

# Небольшая стилизация интерфейса без глобального переопределения всех div.
st.markdown(
    """
    <style>
    .stApp { background-color: #05050c; }
    .stApp h1, .stApp h2, .stApp h3, .stApp p, .stApp label {
        color: #d7dcf0;
    }
    [data-testid="stSidebar"] { background-color: #0a0a16; }
    [data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] label { color: #cdd6f4; }
    [data-testid="stAlert"] { background-color: #0f1226; color: #d7dcf0; }
    [data-testid="stMetricValue"] { color: #ffd580; }
    [data-testid="stMetricLabel"] { color: #9aa3c0; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Задача Кеплера: движение по эллиптической орбите")
st.markdown(
    r"""
    В основе расчёта — полярное уравнение орбиты, полученное в лекции:

    $$
    r(\varphi)=\frac{l}{1+e\cos\varphi},\qquad
    l=\frac{L_z^2}{GMm^2}.
    $$

    Положение планеты во времени строится из закона сохранения момента импульса
    mr2=Lz=const. Уравнение Кеплера через эксцентрическую
    аномалию и методы Ньютона/Халли здесь не используются.
    """
)


def space_theme(fig: go.Figure, height: int = 500) -> go.Figure:
    fig.update_layout(
        paper_bgcolor="#05050c",
        plot_bgcolor="#06060f",
        font=dict(color="#cdd6f4", family="Inter, Arial"),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#cdd6f4")),
        margin=dict(l=45, r=80, t=65, b=60),
        height=height,
    )
    fig.update_xaxes(
        gridcolor="rgba(255,255,255,0.07)",
        zerolinecolor="rgba(255,255,255,0.2)",
        title_font=dict(color="#9aa3c0"),
        tickfont=dict(color="#9aa3c0"),
    )
    fig.update_yaxes(
        gridcolor="rgba(255,255,255,0.07)",
        zerolinecolor="rgba(255,255,255,0.2)",
        title_font=dict(color="#9aa3c0"),
        tickfont=dict(color="#9aa3c0"),
    )
    return fig


# Параметры орбиты.
with st.sidebar:
    st.header("Параметры орбиты")
    e = st.slider(
        "Эксцентриситет e",
        min_value=0.0,
        max_value=0.95,
        value=0.6,
        step=0.01,
        help="e = (r_max - r_min) / (r_max + r_min). При e=0 орбита круговая.",
    )
    a = st.slider(
        "Большая полуось a (а.е.)",
        min_value=0.5,
        max_value=3.0,
        value=1.0,
        step=0.1,
    )
    animation_speed = st.slider("Скорость анимации", 1, 60, 20)
    n_points = st.slider("Количество точек траектории", 100, 2000, 500, 100)

    st.divider()
    st.header("Отображение")
    show_energy = st.checkbox("Закон сохранения энергии", True)
    show_velocity = st.checkbox("График скорости", True)
    show_momentum = st.checkbox("Проверка момента импульса", True)


@st.cache_data(show_spinner="Рассчитываю орбиту по формулам лекции...")
def compute_orbit(eccentricity: float, semi_major_axis: float, points: int):
    return kepler_trajectory(eccentricity, semi_major_axis, points)


data = compute_orbit(e, a, n_points)
v_kms = au_per_year_to_km_per_sec(data["v"])
v_peri_kms = float(au_per_year_to_km_per_sec(data["v_perihelion"]))
v_apo_kms = float(au_per_year_to_km_per_sec(data["v_aphelion"]))

st.info(
    "Орбита рассчитана по формуле "
    r"r()=l/(1+e); "
    "временной шаг получен из сохранения момента импульса. "
    f"Число точек: {n_points}."
)

# Основная орбита и сводные параметры.
col_orbit, col_stats = st.columns([2.1, 1])

with col_orbit:
    fig_orbit = go.Figure()

    # Контур эллипса строится по тому же полярному уравнению, что и траектория.
    outline_x, outline_y = ellipse_outline(a, e, n=1000)
    fig_orbit.add_trace(
        go.Scatter(
            x=outline_x,
            y=outline_y,
            mode="lines",
            line=dict(color="rgba(122, 162, 247, 0.40)", width=1.7),
            name="Орбита",
            hoverinfo="skip",
        )
    )

    # Цвет точки соответствует скорости, рассчитанной из полярных составляющих.
    fig_orbit.add_trace(
        go.Scatter(
            x=data["x"],
            y=data["y"],
            mode="markers",
            marker=dict(
                color=v_kms,
                colorscale="Plasma",
                size=4,
                colorbar=dict(
                    title=dict(text="Скорость, км/с", side="right", font=dict(color="#cdd6f4")),
                    tickfont=dict(color="#9aa3c0"),
                    len=0.55,
                    y=0.5,
                ),
            ),
            name="Планета: скорость на орбите",
            hovertemplate=(
                "x: %{x:.3f} а.е.<br>"
                "y: %{y:.3f} а.е.<br>"
                "v: %{marker.color:.2f} км/с<extra></extra>"
            ),
        )
    )

    trail_length = 15
    fig_orbit.add_trace(
        go.Scatter(
            x=[data["x"][0]],
            y=[data["y"][0]],
            mode="lines",
            line=dict(color="rgba(110, 198, 255, 0.8)", width=3),
            name="След",
        )
    )

    fig_orbit.add_trace(
        go.Scatter(
            x=[data["x"][0]],
            y=[data["y"][0]],
            mode="markers",
            marker=dict(
                size=9,
                color="#6ec6ff",
                symbol="circle",
                line=dict(width=1.5, color="#ffffff"),
            ),
            name="Планета",
        )
    )

    fig_orbit.add_trace(
        go.Scatter(
            x=[0],
            y=[0],
            mode="markers+text",
            marker=dict(
                size=10,
                color="#fff4c0",
                symbol="circle",
                line=dict(width=6, color="rgba(255, 200, 80, 0.25)"),
            ),
            text=["Солнце"],
            textposition="bottom center",
            textfont=dict(size=12, color="#ffd580"),
            name="Солнце",
            showlegend=False,
        )
    )

    # Точки data равномерны по времени, а не по углу phi.
    # Поэтому анимация учитывает ускорение планеты у перигелия.
    frame_indices = np.unique(np.linspace(0, len(data["x"]) - 1, 150, dtype=int))
    frames = []
    for i in frame_indices:
        start = max(0, i - trail_length)
        frames.append(
            go.Frame(
                data=[
                    go.Scatter(x=data["x"][start : i + 1], y=data["y"][start : i + 1]),
                    go.Scatter(x=[data["x"][i]], y=[data["y"][i]]),
                ],
                traces=[2, 3],
                name=f"frame-{i}",
            )
        )
    fig_orbit.frames = frames

    space_theme(fig_orbit, height=600)
    fig_orbit.update_layout(
        title=f"Орбита: e={data['e']:.2f}, a={a:.2f} а.е.",
        xaxis=dict(scaleanchor="y", scaleratio=1, title="X (а.е.)"),
        yaxis=dict(title="Y (а.е.)"),
        hovermode="closest",
        updatemenus=[
            {
                "type": "buttons",
                "showactive": False,
                "x": 0.02,
                "y": -0.12,
                "buttons": [
                    {
                        "label": "Старт",
                        "method": "animate",
                        "args": [
                            None,
                            {
                                "frame": {"duration": max(1, 1000 // animation_speed), "redraw": True},
                                "fromcurrent": True,
                                "transition": {"duration": 0},
                            },
                        ],
                    },
                    {
                        "label": "Пауза",
                        "method": "animate",
                        "args": [
                            [None],
                            {
                                "frame": {"duration": 0, "redraw": False},
                                "mode": "immediate",
                                "transition": {"duration": 0},
                            },
                        ],
                    },
                ],
            }
        ],
    )
    st.plotly_chart(fig_orbit, use_container_width=True)

with col_stats:
    st.subheader("Параметры орбиты")
    st.metric("Период обращения", f"{data['period']:.4f} лет")
    st.metric("Скорость в перигелии", f"{v_peri_kms:.2f} км/с")
    st.metric("Скорость в афелии", f"{v_apo_kms:.2f} км/с")
    st.metric("Отношение v_p / v_a", f"{data['v_perihelion'] / data['v_aphelion']:.3f}")
    st.metric("r перигелия", f"{data['r_min']:.3f} а.е.")
    st.metric("r афелия", f"{data['r_max']:.3f} а.е.")
    st.metric("Параметр орбиты l", f"{data['l']:.5f} а.е.")

    st.divider()
    st.subheader("Проверка физических законов")
    validation_columns = st.columns(2)
    with validation_columns[0]:
        st.metric("Относительный разброс энергии", f"{data['energy_relative_error']:.3e} %")
    with validation_columns[1]:
        st.metric("Относительный разброс момента", f"{data['angular_momentum_relative_error']:.3e} %")

if show_velocity or show_energy or show_momentum:
    left, right = st.columns(2)

    if show_velocity:
        with left:
            # Сортировка нужна, чтобы график v(r) шёл от меньшего r к большему.
            sort_indices = np.argsort(data["r"])
            fig_v = go.Figure()
            fig_v.add_trace(
                go.Scatter(
                    x=data["r"][sort_indices],
                    y=au_per_year_to_km_per_sec(data["v"][sort_indices]),
                    mode="lines",
                    line=dict(color="#ffb454", width=3),
                    name="v(r)",
                )
            )
            space_theme(fig_v, height=350)
            fig_v.update_layout(
                title="Модуль скорости в зависимости от расстояния",
                xaxis_title="Расстояние r (а.е.)",
                yaxis_title="Скорость v (км/с)",
            )
            st.plotly_chart(fig_v, use_container_width=True)

    if show_energy:
        with right:
            fig_energy = go.Figure()
            fig_energy.add_trace(
                go.Scatter(
                    x=data["time"],
                    y=data["kinetic"],
                    mode="lines",
                    line=dict(color="#ffb454", width=2),
                    name="Кинетическая T",
                )
            )
            fig_energy.add_trace(
                go.Scatter(
                    x=data["time"],
                    y=data["potential"],
                    mode="lines",
                    line=dict(color="#7aa2f7", width=2, dash="dash"),
                    name="Потенциальная U",
                )
            )
            fig_energy.add_trace(
                go.Scatter(
                    x=data["time"],
                    y=data["total_energy"],
                    mode="lines",
                    line=dict(color="#73daca", width=3),
                    name="Полная E = T + U",
                )
            )
            space_theme(fig_energy, height=350)
            fig_energy.update_layout(
                title="Закон сохранения механической энергии",
                xaxis_title="Время t (годы)",
                yaxis_title="Удельная энергия (а.е.²/год²)",
            )
            st.plotly_chart(fig_energy, use_container_width=True)

    if show_momentum:
        with st.expander("Подробности проверки момента импульса"):
            st.markdown(
                r"""
                По формулам (15)–(19) лекции удельный момент импульса в декартовых координатах:

                $$
                h_z=xv_y-yv_x=\frac{L_z}{m}=\mathrm{const}.
                $$
                """
            )
            st.write(
                f"Максимальное отклонение от среднего значения: "
                f"{np.max(np.abs(data['angular_momentum_specific'] - np.mean(data['angular_momentum_specific']))):.3e} "
                "а.е.²/год."
            )

with st.expander("Формулы, использованные в расчёте"):
    st.markdown(
        r"""
        **1. Эксцентриситет и параметр орбиты (формулы (37), (39) конспекта):**

        $$
        e=\frac{r_{\max}-r_{\min}}{r_{\max}+r_{\min}},\qquad
        l=\frac{2r_{\min}r_{\max}}{r_{\min}+r_{\max}}.
        $$

        **2. Полярное уравнение орбиты (формула (40)):**

        $$
        r(\varphi)=\frac{l}{1+e\cos\varphi}.
        $$

        **3. Сохранение момента импульса (формула (21)):**

        $$
        \dot\varphi=\frac{L_z}{mr^2}=\frac{h}{r^2},\qquad
        h=\frac{L_z}{m}=\sqrt{GMl}.
        $$

        **4. Скорость через полярные координаты:**

        $$
        v_r=\dot r=\frac{dr}{d\varphi}\dot\varphi,\qquad
        v_\varphi=r\dot\varphi,\qquad
        v=\sqrt{v_r^2+v_\varphi^2}.
        $$

        **5. Энергия (стр. 8 конспекта), на единицу массы:**

        $$
        T=\frac{v^2}{2},\qquad U=-\frac{GM}{r},\qquad E=T+U=\mathrm{const}.
        $$

        **6. Время из сохранения момента импульса (формула (21)):**

        $$
        dt=\frac{r^2}{h}d\varphi,\qquad
        t(\varphi)=\int_0^\varphi\frac{r(\theta)^2}{h}d\theta.
        $$

        Этот интеграл численно вычисляется методом трапеций, чтобы анимация шла равномерно по времени.
        """
    )

st.caption(
    f"Используемая система единиц: а.е., годы, а.е./год; "
    f"GM = 4π² = {MU:.5f} а.е.³/год². "
    "Энергия выводится на единицу массы, поэтому масса планеты сокращается."
)
