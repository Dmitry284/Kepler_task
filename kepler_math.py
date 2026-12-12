"""

Все величины рассчитываются в системе единиц:
расстояние — а.е.;
время — годы;
скорость — а.е./год (для отображения дополнительно переводится в км/с).

Центральное тело — Солнце, поэтому MU = G*M_sun = 4*pi**2 а.е.^3/год^2.
"""
from __future__ import annotations

import numpy as np

# Гравитационный параметр Солнца в системе а.е. — год:
# MU = G*M_sun = 4*pi^2 а.е.^3/год^2.
MU: float = 4.0 * np.pi**2

AU_KM: float = 149_597_870.7
YEAR_SEC: float = 31_557_600.0


def _validate_parameters(a: float, e: float, n_points: int) -> None:
    """Проверка параметров эллиптической орбиты."""
    if not np.isfinite(a) or a <= 0:
        raise ValueError("Большая полуось a должна быть положительным числом.")
    if not np.isfinite(e) or not 0 <= e < 1:
        raise ValueError("Для эллиптической орбиты эксцентриситет должен быть в диапазоне 0 <= e < 1.")
    if not isinstance(n_points, (int, np.integer)) or n_points < 20:
        raise ValueError("Количество точек n_points должно быть целым числом не меньше 20.")


def orbital_parameters(a: float, e: float) -> dict[str, float]:
    """Вычисляет параметры орбиты через формулы из лекционного конспекта.

    Формулы (35)-(39) конспекта:
        e = (r_max - r_min) / (r_max + r_min)
        l = 2*r_min*r_max / (r_min + r_max)
        h = sqrt(MU * l)   (удельный момент импульса)
    """
    if not np.isfinite(a) or a <= 0:
        raise ValueError("Большая полуось a должна быть положительным числом.")
    if not np.isfinite(e) or not 0 <= e < 1:
        raise ValueError("Для эллиптической орбиты требуется 0 <= e < 1.")

    # Для эллипса: r_min = a(1-e), r_max = a(1+e).
    r_min = a * (1.0 - e)
    r_max = a * (1.0 + e)
    e_from_apsides = (r_max - r_min) / (r_max + r_min)

    # Формула (37) лекции: l = 2*r_min*r_max / (r_min + r_max).
    l = 2.0 * r_min * r_max / (r_min + r_max)

    # Из формулы (34) лекции: l = h^2 / MU  =>  h = sqrt(MU*l).
    h = float(np.sqrt(MU * l))

    # Геометрическая малая полуось эллипса: b = a*sqrt(1-e^2).
    b = float(a * np.sqrt(1.0 - e_from_apsides**2))

    return {
        "a": float(a),
        "e": float(e_from_apsides),
        "r_min": float(r_min),
        "r_max": float(r_max),
        "l": float(l),
        "h": h,
        "b": b,
    }


def ellipse_outline(a: float, e: float, n: int = 800) -> tuple[np.ndarray, np.ndarray]:
    """Строит контур орбиты непосредственно по полярному уравнению из лекции.

    Формула (40): r(phi) = l / (1 + e*cos(phi)).
    """
    if not isinstance(n, (int, np.integer)) or n < 20:
        raise ValueError("Количество точек n должно быть целым числом не меньше 20.")
    _validate_parameters(a, e, 20)

    params = orbital_parameters(a, e)
    phi = np.linspace(0.0, 2.0 * np.pi, n, endpoint=True)
    r = params["l"] / (1.0 + params["e"] * np.cos(phi))

    # Переход к декартовым координатам: x = r*cos(phi), y = r*sin(phi).
    x = r * np.cos(phi)
    y = r * np.sin(phi)
    return x, y


def _cumulative_trapezoid(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Накопленный интеграл методом трапеций без зависимости от SciPy."""
    dx = np.diff(x)
    increments = 0.5 * (y[:-1] + y[1:]) * dx
    return np.concatenate(([0.0], np.cumsum(increments)))


def kepler_trajectory(e: float, a: float = 1.0, n_points: int = 500) -> dict:
    """Рассчитывает движение по аналитической орбите из лекционного вывода.

    Уравнение орбиты — формула (40): r(phi) = l / (1 + e*cos(phi)).
    Время определяется из сохранения момента импульса (21): phi_dot = h/r^2.
    Интегрирование dt = r^2/h dphi выполняется методом трапеций на плотной сетке,
    после чего phi(t) восстанавливается интерполяцией. Это даёт равномерные
    по физическому времени сэмплы с правильным ускорением у перигелия.
    """
    _validate_parameters(a, e, n_points)
    params = orbital_parameters(a, e)
    l = params["l"]
    eccentricity = params["e"]
    h = params["h"]  # удельный момент импульса h = L_z/m.

    # Интегрируем dt/dphi = r^2/h на плотной сетке.
    integration_points = max(20_001, 10 * n_points + 1)
    phi_integration = np.linspace(0.0, 2.0 * np.pi, integration_points)
    r_integration = l / (1.0 + eccentricity * np.cos(phi_integration))
    dt_dphi = r_integration**2 / h
    time_integration = _cumulative_trapezoid(dt_dphi, phi_integration)
    period = float(time_integration[-1])

    # Сэмплы через одинаковые промежутки времени.
    time = np.linspace(0.0, period, n_points, endpoint=False)
    phi = np.interp(time, time_integration, phi_integration)

    # Уравнение орбиты: r(phi) = l / (1 + e*cos(phi)).
    denominator = 1.0 + eccentricity * np.cos(phi)
    r = l / denominator

    # Производная полярного уравнения по phi:
    # dr/dphi = l*e*sin(phi) / (1 + e*cos(phi))^2.
    dr_dphi = l * eccentricity * np.sin(phi) / denominator**2

    # Формула (21): phi_dot = h/r^2.
    phi_dot = h / r**2

    # Правило дифференцирования сложной функции (26): dr/dt = (dr/dphi)*(dphi/dt).
    r_dot = dr_dphi * phi_dot

    # Полярные составляющие скорости: v_r = dr/dt; v_phi = r*phi_dot.
    v_r = r_dot
    v_phi = r * phi_dot

    # Переход от полярных составляющих к декартовым:
    # vx = v_r*cos(phi) - v_phi*sin(phi)
    # vy = v_r*sin(phi) + v_phi*cos(phi).
    v_x = v_r * np.cos(phi) - v_phi * np.sin(phi)
    v_y = v_r * np.sin(phi) + v_phi * np.cos(phi)

    # Координаты из полярной системы: x = r*cos(phi), y = r*sin(phi).
    x = r * np.cos(phi)
    y = r * np.sin(phi)

    # Модуль скорости: v^2 = v_r^2 + v_phi^2.
    v = np.sqrt(v_r**2 + v_phi**2)

    # Энергия на единицу массы: T = v^2/2; U = -MU/r; E = T + U.
    kinetic = 0.5 * v**2
    potential = -MU / r
    total_energy = kinetic + potential

    # В перигелии и афелии радиальная скорость равна нулю.
    # Из формулы (41): h = r_min*v_max = r_max*v_min.
    v_perihelion = h / params["r_min"]
    v_aphelion = h / params["r_max"]

    # Эталонная полная энергия (через перигелий) для нормировки ошибки.
    energy_reference = 0.5 * v_perihelion**2 - MU / params["r_min"]

    # Независимая численная проверка момента импульса: h_z = x*vy - y*vx.
    h_check = x * v_y - y * v_x
    h_drift = float(np.max(h_check) - np.min(h_check))
    h_relative_error = float(h_drift / abs(h) * 100.0)

    # Численная проверка сохранения удельной механической энергии.
    energy_drift = float(np.max(total_energy) - np.min(total_energy))
    energy_relative_error = float(energy_drift / abs(energy_reference) * 100.0)

    return {
        "x": x,
        "y": y,
        "r": r,
        "v": v,
        "v_r": v_r,
        "v_phi": v_phi,
        "v_x": v_x,
        "v_y": v_y,
        "kinetic": kinetic,
        "potential": potential,
        "total_energy": total_energy,
        "energy_reference": float(energy_reference),
        "energy_drift": energy_drift,
        "energy_relative_error": energy_relative_error,
        "angular_momentum_specific": h_check,
        "angular_momentum_drift": h_drift,
        "angular_momentum_relative_error": h_relative_error,
        "phi": phi,
        "phi_dot": phi_dot,
        "time": time,
        "period": period,
        "v_perihelion": float(v_perihelion),
        "v_aphelion": float(v_aphelion),
        "a": params["a"],
        "b": params["b"],
        "e": params["e"],
        "l": l,
        "h": h,
        "r_min": params["r_min"],
        "r_max": params["r_max"],
    }


def au_per_year_to_km_per_sec(velocity) -> np.ndarray:
    """Переводит скорость из а.е./год в км/с."""
    return np.asarray(velocity) * AU_KM / YEAR_SEC
