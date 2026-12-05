"""Small ReSpecTh-style XML files (methane / GRI-Mech 3.0) for the standalone backend tests."""
from pathlib import Path

HEAD = """<experiment>
    <experimentType>{etype}</experimentType>
    <apparatus><kind>{kind}</kind></apparatus>
    <commonProperties>
{common}
        <property name="initial composition" sourcetype="reported">
{comp}
        </property>
    </commonProperties>
"""


def _comp(X):
    return "\n".join(f'            <component><speciesLink preferredKey="{s}"/>'
                     f'<amount units="mole fraction">{x}</amount></component>'
                     for s, x in X.items())


def write_fixtures(d: Path) -> dict:
    d.mkdir(parents=True, exist_ok=True)
    stoich = {"CH4": 0.095, "O2": 0.19, "N2": 0.715}
    # shock tube IDT, 3 points
    st = HEAD.format(etype="ignition delay measurement", kind="shock tube", common="",
                     comp=_comp(stoich)) + """    <dataGroup id="dg1">
        <property name="temperature" id="x1" units="K"/>
        <property name="pressure" id="x2" units="atm"/>
        <property name="ignition delay" id="x3" units="us"/>
        <dataPoint><x1>1400</x1><x2>10</x2><x3>300</x3></dataPoint>
        <dataPoint><x1>1600</x1><x2>10</x2><x3>60</x3></dataPoint>
        <dataPoint><x1>1800</x1><x2>20</x2><x3>15</x3></dataPoint>
    </dataGroup>
    <ignitionType target="OH*" type="d/dt max"/>
</experiment>
"""
    # RCM with a volume history (compression ratio ~ 9 in 20 ms)
    import numpy as np
    t = np.linspace(0.0, 0.03, 61)
    V = np.where(t < 0.02, 1.0 - (1 - 1 / 9.0) * (t / 0.02) ** 2, 1 / 9.0)
    prof = "\n".join(f"        <dataPoint><x4>{a:.6e}</x4><x5>{b:.6e}</x5></dataPoint>"
                     for a, b in zip(t, V))
    rcm = HEAD.format(etype="ignition delay measurement", kind="rapid compression machine",
                      common="", comp=_comp(stoich)) + f"""    <dataGroup id="dg1">
        <property name="temperature" id="x1" units="K"/>
        <property name="pressure" id="x2" units="bar"/>
        <property name="ignition delay" id="x3" units="ms"/>
        <dataPoint><x1>560</x1><x2>1.5</x2><x3>5</x3></dataPoint>
    </dataGroup>
    <ignitionType target="p" type="d/dt max"/>
    <dataGroup id="dg2" label="V-t history" dataPointLink="1">
        <property name="time" id="x4" units="s"/>
        <property name="volume" id="x5" units="cm3"/>
{prof}
    </dataGroup>
</experiment>
"""
    jsr = HEAD.format(etype="jet stirred reactor measurement", kind="stirred reactor",
                      common='        <property name="pressure" units="atm"><value>1</value></property>\n'
                             '        <property name="residence time" units="s"><value>0.1</value></property>\n'
                             '        <property name="volume" units="cm3"><value>30</value></property>',
                      comp=_comp({"CH4": 0.01, "O2": 0.02, "N2": 0.97})) + """    <dataGroup id="dg1">
        <property name="temperature" id="x1" units="K"/>
        <property name="composition" id="x2" units="mole fraction"><speciesLink preferredKey="CO"/></property>
        <property name="composition" id="x3" units="mole fraction"><speciesLink preferredKey="CH4"/></property>
        <dataPoint><x1>1100</x1><x2>1e-3</x2><x3>5e-3</x3></dataPoint>
        <dataPoint><x1>1250</x1><x2>3e-3</x2><x3>1e-3</x3></dataPoint>
    </dataGroup>
</experiment>
"""
    lbv = HEAD.format(etype="laminar burning velocity measurement", kind="flame",
                      common='        <property name="temperature" units="K"><value>300</value></property>\n'
                             '        <property name="pressure" units="atm"><value>1</value></property>',
                      comp=_comp(stoich)) + """    <dataGroup id="dg1">
        <property name="equivalence ratio" id="x1" units="unitless"/>
        <property name="laminar burning velocity" id="x2" units="cm/s"/>
        <dataPoint><x1>1.0</x1><x2>36</x2></dataPoint>
    </dataGroup>
</experiment>
"""
    files = {"ST_CH4": st, "RCM_CH4": rcm, "JSR_CH4": jsr, "LBV_CH4": lbv}
    out = {}
    for k, txt in files.items():
        f = d / f"{k}.xml"
        f.write_text(txt)
        out[k] = f
    return out
