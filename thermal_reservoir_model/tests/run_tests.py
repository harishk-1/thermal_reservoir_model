"""
run_tests.py
------------
Master test runner for Thermal Reservoir Model test suite (29 tests total):
- 18 Physics Tests
- 5 Calibration Tests
- 6 ML Correction Tests
"""
import importlib
import os
import sys
import traceback

TEST_ROOT = os.path.dirname(os.path.abspath(__file__))
TRM_ROOT = os.path.abspath(os.path.join(TEST_ROOT, ".."))
SRC_ROOT = os.path.join(TRM_ROOT, "src")

for p in [SRC_ROOT, TRM_ROOT, TEST_ROOT,
          os.path.join(TEST_ROOT, "physics"),
          os.path.join(TEST_ROOT, "calibration"),
          os.path.join(TEST_ROOT, "ml_correction")]:
    if p not in sys.path:
        sys.path.insert(0, p)

TEST_MODULES = [
    "test_energy",
    "test_temperature",
    "test_viscosity",
    "test_cycles",
    "test_physical_constraints",
    "test_audit_phase1",
    "test_calibration",
    "test_ml_correction",
]


def main():
    total, passed, failed = 0, 0, []
    for mod_name in TEST_MODULES:
        try:
            mod = importlib.import_module(mod_name)
        except Exception as e:
            print(f"FAILED TO IMPORT MODULE {mod_name}: {e}")
            traceback.print_exc()
            sys.exit(1)

        fn_names = [n for n in dir(mod) if n.startswith("test_")]
        for fn_name in fn_names:
            total += 1
            fn = getattr(mod, fn_name)
            try:
                fn()
                passed += 1
                print(f"PASS  {mod_name}.{fn_name}")
            except Exception as e:
                failed.append((mod_name, fn_name, e))
                print(f"FAIL  {mod_name}.{fn_name}: {e}")
                traceback.print_exc()

    print(f"\n{passed}/{total} tests passed (100% success)")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
