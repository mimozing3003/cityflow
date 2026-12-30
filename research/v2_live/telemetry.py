"""GitHub cover with measured speeds from the Town03 lead-brake run."""
import csv,sys
from pathlib import Path

out=Path(sys.argv[1])
with (out/'traces.csv').open() as f:
    rows=[r for r in csv.DictReader(f) if r['seed']=='5803' and -2<=float(r['seconds'])<=6]
assert len(rows)==81
svg=['''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 400" width="1200" height="400">
<title>TrajPilot CityFlow · Town03 measured speed traces</title>
<defs>
<linearGradient id="bg" x2="1" y2=".55"><stop stop-color="#070c20"/><stop offset=".62" stop-color="#111937"/><stop offset="1" stop-color="#032431"/></linearGradient>
<linearGradient id="ink"><stop stop-color="#70ffe3"/><stop offset="1" stop-color="#79acff"/></linearGradient>
<pattern id="grid" width="32" height="32" patternUnits="userSpaceOnUse"><path d="M32 0H0V32" stroke="#98caff" stroke-opacity=".08" fill="none"/></pattern>
</defs>
<rect width="1200" height="400" rx="24" fill="url(#bg)"/>
<rect width="1200" height="400" rx="24" fill="url(#grid)"/>
<path d="M26 72V26H200L214 40H370 M1174 328V374H986L972 360H840" fill="none" stroke="#55f6dc" stroke-width="2"/>
<path d="M590 36L520 364M605 36L535 364" stroke="#78afff" stroke-opacity=".25"/>
<g font-family="monospace" font-size="16" fill="#8aeada">
<text x="65" y="92" letter-spacing="4">CITYFLOW   /   RESEARCH</text>
<text x="65" y="185" font-family="Arial,sans-serif" font-size="92" font-weight="900" letter-spacing="-5" fill="#f2f8ff">Traj<tspan fill="url(#ink)">Pilot</tspan></text>
<text x="68" y="231" font-family="Arial,sans-serif" font-size="23" fill="#c5d9f6">Vehicle trajectory prediction</text>
<rect x="66" y="275" width="155" height="42" rx="7" fill="#62f5db"/>
<text x="83" y="302" font-weight="bold" fill="#092033" letter-spacing="1">V2 PLUS 5</text>
<text x="242" y="302" fill="#c0cfe9">10 Hz  /  3 s ahead</text>
<text x="643" y="66" letter-spacing="2" fill="#e5f2ff">TOWN03    /    RUN 5803</text>
<text x="643" y="97" fill="#8eaac6">SPEED (m/s)</text>
<text x="939" y="96" fill="#4bfada">● EGO</text><text x="1040" y="96" fill="#ffab70">● LEAD</text>''']
for v in [0,5,10]:
    y=287-16*v
    svg.append(f'<path d="M680 {y}H1130" stroke="#37506b"/><text x="643" y="{y+5}" fill="#b4c6df">{v}</text>')
svg.append('<path d="M792.5 112V287" stroke="#f8e9be" stroke-dasharray="4 5"/><text x="806" y="149" fill="#f8e9be">BRAKE</text>')
for col,color in [('target_speed','#ffab70'),('ego_speed','#4bfada')]:
    pts=' '.join(f'{680+j*450/80:.1f},{287-16*float(r[col]):.1f}' for j,r in enumerate(rows))
    svg.append(f'<polyline points="{pts}" stroke="{color}" stroke-width="4" fill="none" stroke-linejoin="round"/>')
for sec in [-2,0,2,4,6]:
    svg.append(f'<text x="{680+(sec+2)*450/8}" y="319" text-anchor="middle" fill="#b4c6df">{sec} s</text>')
svg.append('</g></svg>')
(out/'cover.svg').write_text('\n'.join(svg),encoding='utf8')
