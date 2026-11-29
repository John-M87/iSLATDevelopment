"""PlotAxisRegistry holds the standard properties without Intensity being imported."""

import subprocess
import sys

from iSLAT.Modules.DataTypes.PlotAxisRegistry import PlotAxisRegistry, register_standard_entries


def test_standard_entries_without_intensity():
    code = (
        "import sys\n"
        "from iSLAT.Modules.DataTypes.PlotAxisRegistry import PlotAxisRegistry as R\n"
        "assert 'iSLAT.Modules.DataTypes.Intensity' not in sys.modules\n"
        "print(','.join(R.keys()))\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    keys = out.stdout.strip().split(",")
    assert keys[:3] == ["wavelength", "eu", "e_low"]
    assert {"rd_yax", "tau", "vib_band", "molecule"} <= set(keys)


def test_register_standard_entries_restores_after_clear():
    saved = dict(PlotAxisRegistry._entries)
    try:
        PlotAxisRegistry.clear()
        register_standard_entries()
        assert PlotAxisRegistry.get("rd_yax") is not None
        assert PlotAxisRegistry.canonical_key("lam") == "wavelength"
    finally:
        PlotAxisRegistry._entries.clear()
        PlotAxisRegistry._entries.update(saved)
