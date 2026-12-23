"""Verify the boundary of the sweep tabletop using the shipped collision geom."""

from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco


def test_sweep_table_support_ends_at_the_visible_edge():
    scene = Path(__file__).parent / "models" / "yam_sweep_scene.xml"
    tabletop = ET.parse(scene).find(".//geom[@name='table_plane']")
    assert tabletop is not None
    model = mujoco.MjModel.from_xml_string(
        f"""<mujoco><worldbody>
          {ET.tostring(tabletop, encoding="unicode")}
          <body name="above_table" pos="0.6 0 0.82">
            <freejoint/><geom type="sphere" size="0.015"/>
          </body>
          <body name="past_edge" pos="0.96 0 0.82">
            <freejoint/><geom type="sphere" size="0.015"/>
          </body>
        </worldbody></mujoco>"""
    )
    data = mujoco.MjData(model)
    mujoco.mj_step(model, data, nstep=250)
    assert 0.76 < data.body("above_table").xpos[2] < 0.78
    assert data.body("past_edge").xpos[2] < 0.60
