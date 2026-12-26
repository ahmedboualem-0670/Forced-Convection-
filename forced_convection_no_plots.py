"""FORCED CONVECTION - AIR FLOW IN A SMOOTH CIRCULAR TUBE
Educational engineering model.

Assumptions and limits:
- Ideal-gas dry air; properties evaluated at bulk temperature.
- Fully developed internal-flow approximations.
- Laminar heat transfer: Nu = 3.66 (constant wall temperature).
- Transitional heat-transfer estimate (2300 <= Re < 3000): smooth
  interpolation between the laminar value and Gnielinski at Re=3000.
  This is an engineering bridge, not a universal transition correlation.
- Re >= 3000: Gnielinski correlation with Petukhov smooth-tube friction factor.
- Darcy-Weisbach pressure loss; minor losses are neglected.
- Heat rate uses q = h*A*(T_wall-T_bulk), not a full axial energy balance.

Use for education/preliminary estimates, not final equipment design.
"""

import numpy as np

# ---------------- USER INPUTS ----------------
D = 0.020                 # Tube inner diameter [m]
L = 1.0                   # Tube length [m]
T_wall_C = 100.0          # Wall temperature [degC]
T_bulk_C = 50.0           # Bulk air temperature [degC]
P_abs = 101325.0          # Absolute pressure [Pa]
V_in = 5.0                # Mean inlet velocity [m/s]
roughness = 0.0           # Absolute roughness [m]; 0 for smooth tube

# Air constants
R_AIR = 287.05            # [J/(kg K)]
CP_AIR = 1006.0            # [J/(kg K)]


def _require_finite_positive(name, value):
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a finite positive number.")


def validate_inputs(T_bulk_C, P_Pa, V, D, L, T_wall_C, roughness=0.0):
    """Validate user inputs before performing calculations."""
    for name, value in (("Bulk temperature [°C]", T_bulk_C),
                        ("Wall temperature [°C]", T_wall_C),
                        ("Absolute pressure [Pa]", P_Pa),
                        ("Mean velocity [m/s]", V),
                        ("Tube diameter [m]", D),
                        ("Tube length [m]", L)):
        if not np.isfinite(value):
            raise ValueError(f"{name} must be a finite number.")
    if T_bulk_C <= -273.15 or T_wall_C <= -273.15:
        raise ValueError("Temperatures must be above absolute zero (-273.15 °C).")
    _require_finite_positive("Absolute pressure [Pa]", P_Pa)
    _require_finite_positive("Mean velocity [m/s]", V)
    _require_finite_positive("Tube diameter [m]", D)
    _require_finite_positive("Tube length [m]", L)
    if not np.isfinite(roughness) or roughness < 0:
        raise ValueError("Surface roughness must be a finite non-negative number.")
    if roughness >= D:
        raise ValueError("Surface roughness must be smaller than tube diameter.")


def air_properties(T_K, P_Pa):
    """Approximate dry-air properties at temperature T [K] and pressure P [Pa]."""
    _require_finite_positive("Absolute temperature [K]", T_K)
    _require_finite_positive("Absolute pressure [Pa]", P_Pa)
    rho = P_Pa / (R_AIR * T_K)
    mu = 1.458e-6 * T_K**1.5 / (T_K + 110.4)  # Sutherland [Pa.s]
    k = 0.0241 * (T_K / 273.15)**0.9          # approximate [W/(m K)]
    cp = CP_AIR
    Pr = mu * cp / k
    return rho, mu, k, cp, Pr


def friction_factor_darcy(Re, relative_roughness=0.0):
    """Darcy friction factor: laminar 64/Re, turbulent Haaland estimate."""
    if not np.isfinite(Re) or Re <= 0:
        return np.nan
    if Re < 2300:
        return 64.0 / Re
    return (-1.8 * np.log10((relative_roughness / 3.7)**1.11 + 6.9 / Re))**-2


def gnielinski_nusselt(Re, Pr):
    """Gnielinski correlation (commonly used for 3000 <= Re <= 5e6)."""
    f_petukhov = (0.79 * np.log(Re) - 1.64)**-2
    numerator = (f_petukhov / 8.0) * (Re - 1000.0) * Pr
    denominator = 1.0 + 12.7 * np.sqrt(f_petukhov / 8.0) * (Pr**(2.0 / 3.0) - 1.0)
    return numerator / denominator


def nusselt_number(Re, Pr):
    """Return Nusselt number and regime, avoiding a correlation gap/jump."""
    if not np.isfinite(Re) or Re <= 0 or not np.isfinite(Pr) or Pr <= 0:
        return np.nan, "Invalid"
    if Re < 2300:
        return 3.66, "Laminar"
    if Re < 3000:
        # Smoothstep blend across the uncertain transition band.
        # It avoids an abrupt undefined value, but remains an approximation.
        x = (Re - 2300.0) / (3000.0 - 2300.0)
        weight = x * x * (3.0 - 2.0 * x)
        nu_at_3000 = gnielinski_nusselt(3000.0, Pr)
        Nu = (1.0 - weight) * 3.66 + weight * nu_at_3000
        return Nu, "Transition (interpolated estimate)"
    return gnielinski_nusselt(Re, Pr), "Turbulent / Gnielinski"


def calculate(T_bulk_C, P_Pa, V, D, L, T_wall_C, roughness=0.0):
    validate_inputs(T_bulk_C, P_Pa, V, D, L, T_wall_C, roughness)
    T = T_bulk_C + 273.15
    rho, mu, k, cp, Pr = air_properties(T, P_Pa)
    area = np.pi * D**2 / 4.0
    Re = rho * V * D / mu
    Nu, regime = nusselt_number(Re, Pr)
    h = Nu * k / D if np.isfinite(Nu) else np.nan
    mdot = rho * V * area
    f = friction_factor_darcy(Re, roughness / D)
    delta_p = f * (L / D) * (rho * V**2 / 2.0)
    q_dot = h * (np.pi * D * L) * (T_wall_C - T_bulk_C) if np.isfinite(h) else np.nan
    return {"rho": rho, "mu": mu, "k": k, "cp": cp, "Pr": Pr,
            "Re": Re, "Nu": Nu, "h": h, "regime": regime,
            "mdot": mdot, "friction_factor": f, "delta_p": delta_p,
            "q_dot": q_dot, "area": area}


def print_results(title, result):
    print("\n" + title)
    print("-" * 62)
    for key, label, unit in [
        ("rho", "Density", "kg/m^3"),
        ("mu", "Dynamic viscosity", "Pa.s"),
        ("k", "Thermal conductivity", "W/(m K)"),
        ("Pr", "Prandtl number", "-"),
        ("Re", "Reynolds number", "-"),
        ("Nu", "Nusselt number", "-"),
        ("h", "Convection coefficient", "W/(m^2 K)"),
        ("mdot", "Mass flow rate", "kg/s"),
        ("friction_factor", "Darcy friction factor", "-"),
        ("delta_p", "Pressure drop", "Pa"),
        ("q_dot", "Heat transfer rate (Newton law)", "W")]:
        value = result[key]
        print(f"{label:34s}: {value:12.5g} {unit}" if np.isfinite(value)
              else f"{label:34s}: Not estimated")
    print(f"{'Flow regime':34s}: {result['regime']}")


def run_tests():
    """Small automated checks for calculations, transition and input validation."""
    base = calculate(T_bulk_C, P_abs, V_in, D, L, T_wall_C, roughness)
    assert np.isfinite(base["Re"]) and base["Re"] > 0
    assert np.isfinite(base["Nu"]) and base["Nu"] > 0
    assert np.isfinite(base["h"]) and base["h"] > 0
    assert np.isfinite(base["delta_p"]) and base["delta_p"] > 0
    for re in (2299.0, 2300.0, 2500.0, 2999.0, 3000.0, 10000.0, 10001.0):
        nu, _ = nusselt_number(re, 0.71)
        assert np.isfinite(nu) and nu > 0, f"Invalid Nu at Re={re}"
    # The transition bridge should approach its endpoints continuously.
    nu_left, _ = nusselt_number(2300.0, 0.71)
    nu_right, _ = nusselt_number(3000.0, 0.71)
    assert abs(nu_left - 3.66) < 1e-10
    assert np.isfinite(nu_right)
    try:
        calculate(T_bulk_C, P_abs, V_in, 0.0, L, T_wall_C, roughness)
    except ValueError:
        pass
    else:
        raise AssertionError("Zero diameter should be rejected")
    try:
        calculate(T_bulk_C, P_abs, V_in, D, -1.0, T_wall_C, roughness)
    except ValueError:
        pass
    else:
        raise AssertionError("Negative length should be rejected")
    print("\nAUTOMATED TESTS: all passed")


def main():
    result = calculate(T_bulk_C, P_abs, V_in, D, L, T_wall_C, roughness)
    print_results("BASE CASE: FORCED CONVECTION IN A TUBE", result)
    print("\nMODEL NOTES")
    print("-" * 62)
    print("Pressure is absolute; temperatures are entered in °C and calculated in K.")
    print("Pressure loss includes wall friction only; minor losses are neglected.")
    print("Air properties are approximate and evaluated at bulk temperature.")
    print("For 2300 <= Re < 3000, Nu is an interpolated transition estimate.")
    print("For Re >= 3000, the Gnielinski correlation is used.")
    print("The transition interpolation is approximate, not a universal correlation.")
    run_tests()


if __name__ == "__main__":
    main()
