"""Linear static strength margins using the material and interface limits of the solve."""

import numpy as np


def factor(index):
    """Capacity / demand. No demand has an unbounded factor."""
    x = np.asarray(index)
    return np.divide(1.0, x, out=np.full_like(x, np.inf, dtype=float), where=x > 0)


def margins(vm, strength, interface):
    bulk = float(vm) / strength
    peak = max(bulk, interface)
    return {
        "bulk_strength_MPa": float(strength),
        "material_min": 1 / bulk if bulk else None,
        "interface_min": 1 / float(interface) if interface else None,
        "combined_min": 1 / float(peak) if peak else None,
        "governing": ("interface" if interface > bulk else "material")
        if peak
        else None,
    }


def bond_demand(mesh):
    values = np.zeros(len(mesh["p"]))
    for column in mesh["bond"].T:
        np.maximum.at(values, column, mesh["ratio"])
    return values[mesh["t"]].max(axis=1)


def display_factor(value):
    return "∞" if value is None or np.isinf(value) else f"{value:.4g}"


def summary_text(vm, strength, interface, displacement):
    sf = margins(vm, strength, interface)
    return (
        f"von Mises 최대   {vm:.4g} MPa     ·     최대 변위   {displacement:.4g} mm\n"
        f"최소 안전율   재료 {display_factor(sf['material_min'])}    "
        f"층간 {display_factor(sf['interface_min'])}    "
        f"통합 {display_factor(sf['combined_min'])}"
    )
