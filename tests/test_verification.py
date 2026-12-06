"""Pytest verification suite (strict `-W error`) for Exact 2D SU(2) Yang-Mills v2."""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "verification"))

import verify_zero_float as vzf  # noqa: E402


def test_zero_float_ast_audit() -> None:
    violations = vzf.audit_zero_float_ast(ROOT / "verification" / "verify_zero_float.py")
    assert violations == [], f"Found float violations: {violations}"


def test_first_rail_moments() -> None:
    res = vzf.verify_first_rail_moments(12)
    assert res["status"] == "ok"


def test_weyl_moments_and_orthogonality() -> None:
    res = vzf.verify_weyl_moments_and_orthogonality(8)
    assert res["status"] == "ok"


def test_orbital_chebyshev_law() -> None:
    res = vzf.verify_orbital_chebyshev_law(8)
    assert res["status"] == "ok"


def test_jacobi_triple_product_heat_kernel() -> None:
    res = vzf.verify_jacobi_triple_product_heat_kernel(28)
    assert res["status"] == "ok"


def test_noncommutative_tree_cotree_transport() -> None:
    res = vzf.verify_noncommutative_tree_cotree_transport()
    assert res["status"] == "ok"


def test_s2_clebsch_gordan_coefficients() -> None:
    res = vzf.verify_s2_clebsch_gordan_coefficients(4)
    assert res["status"] == "ok"
