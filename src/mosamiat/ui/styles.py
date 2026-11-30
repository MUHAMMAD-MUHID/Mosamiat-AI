"""Shared styles for the forecast desk."""

import streamlit as st

CSS = """
/* Native widgets and charts inherit the selected theme from .streamlit/config.toml. */
.stMainBlockContainer {
  --edge: color-mix(in srgb, currentColor 17%, transparent);
  --muted-surface: color-mix(in srgb, currentColor 4%, transparent);
  max-width: 84rem;
  padding: 3.05rem clamp(1.15rem, 4vw, 4.25rem) 3.5rem;
}

header[data-testid="stHeader"] {
  background: transparent;
  height: 2.9rem;
  pointer-events: none;
}

header[data-testid="stHeader"] button { pointer-events: auto; }

.st-key-masthead { padding: .15rem 0 .3rem; }
.mast { display: flex; align-items: center; gap: .7rem; }
.mast strong {
  display: block;
  font-size: 1.63rem;
  font-weight: 730;
  letter-spacing: -.065em;
  line-height: 1.02;
}

.mast small {
  display: block;
  margin-top: .25rem;
  font-size: .78rem;
  line-height: 1.2;
  opacity: .8;
}

.insignia {
  display: block;
  position: relative;
  flex: none;
  width: 2.9rem;
  height: 2.9rem;
  border: 1px solid #67cde66b;
  border-radius: .83rem;
  background: linear-gradient(142deg, #254162, #102743 72%);
  box-shadow: inset 0 0 14px #67cde628;
}

.insignia::before {
  position: absolute;
  content: "";
  width: 1.18rem;
  height: .59rem;
  left: .81rem;
  top: .67rem;
  border-radius: 4rem 4rem 0 0;
  background: #ffd099;
}

.insignia::after {
  position: absolute;
  content: "";
  left: .47rem;
  right: .47rem;
  top: 1.43rem;
  height: 2px;
  border-radius: 1rem;
  background: #a1e9fa;
  box-shadow: 0 .34rem 0 -.2px #a1e9fa, 0 .68rem 0 -.45px #a1e9fa;
}

.statusline {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: .35rem .85rem;
  font-size: .91rem;
}

.status-source { border-left: 1px solid var(--edge); padding-left: .85rem; }

.status-chip, .tag {
  display: inline-flex;
  gap: .42rem;
  align-items: center;
  padding: .23rem .66rem;
  border-radius: 2rem;
  font-size: .86rem;
  font-weight: 660;
  line-height: 1.35;
  background: color-mix(in srgb, currentColor 8%, transparent);
}

.status-chip::before {
  content: "";
  background: currentColor;
  border-radius: 50%;
  width: .37rem;
  height: .37rem;
}

.status-chip.verified { color: #165740; background: #d9f6ec; }
.status-chip.aged, .tag.advisory { color: #67410c; background: #ffedcb; }
.tag.elevated { color: #79283c; background: #ffe0e8; }

[data-testid="stTabs"] [role="tablist"] {
  gap: clamp(.5rem, 2vw, 1.7rem);
  margin-bottom: .45rem;
}

[data-testid="stTabs"] [role="tab"] {
  min-height: 2.9rem;
  padding-inline: .5rem;
  font-weight: 650;
}

[data-testid="stTabs"] [role="tab"] p { font-size: .96rem; }

.stMainBlockContainer [data-testid="stCaptionContainer"] {
  color: inherit;
  opacity: .83;
}

.stMainBlockContainer [data-testid="stVegaLiteChart"] .role-axis text {
  fill: currentColor;
  opacity: .86;
}

.weather-icon {
  font-family: "Material Symbols Rounded", sans-serif;
  font-weight: normal;
  font-style: normal;
  font-feature-settings: "liga";
  line-height: 1;
  letter-spacing: normal;
  display: inline-block;
  font-size: 1.25rem;
  white-space: nowrap;
}

.weather-hero {
  --sky: #403e786b;
  --hero-ink: #f6faff;
  color: var(--hero-ink);
  display: grid;
  grid-template-columns: minmax(0, 1fr) auto;
  align-items: end;
  gap: 1.25rem;
  padding: clamp(1.35rem, 4vw, 3.3rem);
  min-height: 23rem;
  border: 1px solid #ffffff35;
  border-radius: clamp(1rem, 2.1vw, 1.8rem);
  overflow: hidden;
  background-color: #142740;
  background-image:
    linear-gradient(90deg, #071527 1%, #071527e8 19%, #0c203785 48%, #0a152324 79%),
    linear-gradient(0deg, #08152580, transparent 55%, var(--sky)),
    var(--city-photo, none);
  background-size: cover;
  background-position: center, center, center 49%;
  box-shadow: 0 14px 34px #050e243a;
}

.weather-hero.day { --sky: #1284b470; }
.weather-hero.gold { --sky: #eb9b5682; }
.weather-hero.rain { --sky: #617597a6; }

.hero-location {
  display: flex;
  align-items: center;
  gap: .35rem;
  color: #bee9fc;
  font-size: .91rem;
  font-weight: 620;
}

.hero-location .weather-icon { font-size: 1.05rem; }

.weather-hero h1 {
  margin: .45rem 0 1rem;
  padding: 0;
  color: var(--hero-ink);
  font-weight: 670;
  font-size: clamp(2.65rem, 6.3vw, 5.4rem);
  line-height: .91;
  letter-spacing: -.07em;
}

.hero-reading {
  line-height: .95;
  font-weight: 470;
  font-variant-numeric: tabular-nums;
  letter-spacing: -.075em;
  font-size: clamp(3.15rem, 7.3vw, 6rem);
}

.hero-reading span {
  font-size: .42em;
  vertical-align: .85em;
  margin-left: .34em;
  letter-spacing: -.03em;
  color: #c9edff;
}

.hero-condition, .hero-time {
  margin: .45rem 0 0;
  font-size: .96rem;
  line-height: 1.3;
  color: #d6eafe;
}

.hero-condition { color: #fff; font-size: 1.09rem; font-weight: 640; }

.hero-side { min-width: 14rem; }
.hero-range {
  display: grid;
  gap: .52rem;
  margin: 0;
  padding: 1rem 1.15rem;
  border: 1px solid #bfe5ff52;
  border-radius: 1rem;
  background: #0a1c30d9;
  backdrop-filter: blur(9px);
}

.hero-range div { display: flex; align-items: baseline; justify-content: space-between; gap: 1.4rem; }
.hero-range dt { font-size: .91rem; color: #d2e8fa; }
.hero-range dd { margin: 0; font-variant-numeric: tabular-nums; font-size: 1.04rem; font-weight: 680; }
.photo-caption {
  display: block;
  margin-top: .55rem;
  text-align: right;
  color: #ecf5ff;
  font-size: .78rem;
  text-shadow: 0 1px 8px #071321, 0 1px 2px #071321;
}

.stMainBlockContainer :is(.metric-grid, .insight-grid) { padding: 0; }

.metric-grid, .insight-grid {
  margin: 0 0 .7rem;
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: .7rem;
}

.metric-tile {
  position: relative;
  display: grid;
  align-content: space-between;
  min-width: 0;
  min-height: 8.5rem;
  padding: .85rem .95rem .72rem;
  border: 1px solid var(--edge);
  border-radius: 1.1rem;
  background: var(--muted-surface);
  --metric-color: #34879e;
}

.metric-tile.temperature_c, .metric-tile.uv_index { --metric-color: #b6732a; }
.metric-tile.aqi_value { --metric-color: #8461b8; }
.metric-tile.humidity_pct, .metric-tile.wind_speed_mps, .metric-tile.wind_direction_deg {
  --metric-color: #31887a;
}

.metric-tile dt {
  display: flex;
  gap: .37rem;
  align-items: center;
  font-size: .91rem;
  font-weight: 650;
  line-height: 1.15;
}

.metric-tile .weather-icon {
  color: color-mix(in srgb, var(--metric-color) 62%, currentColor);
  font-size: 1.16rem;
}

.metric-tile dd, .insight-grid dd { margin: 0; }
.metric-tile dt + dd {
  margin-top: .35rem;
  font-size: clamp(1.4rem, 3vw, 1.98rem);
  line-height: 1.1;
  font-weight: 670;
  letter-spacing: -.045em;
  font-variant-numeric: tabular-nums;
}

.metric-detail { font-size: .81rem; opacity: .82; line-height: 1.2; }
.insight-grid {
  grid-template-columns: repeat(3, minmax(0, 1fr));
  border-block: 1px solid var(--edge);
  gap: 0 .8rem;
}

.insight-grid > div { padding: .78rem .06rem; }
.insight-grid > div:nth-child(n + 4) { border-top: 1px solid var(--edge); }
.insight-grid dt { font-size: .9rem; font-weight: 640; }
.insight-grid dt + dd { font-size: 1.48rem; font-weight: 650; letter-spacing: -.035em; }
.insight-grid .insight-time { font-size: .84rem; opacity: .84; }

.outlook-notice {
  display: flex;
  align-items: start;
  gap: .65rem;
  padding: .75rem .85rem;
  border-inline-start: 3px solid #4c9db5;
  border-radius: .25rem .7rem .7rem .25rem;
  background: var(--muted-surface);
}

.outlook-notice strong, .outlook-notice p { font-size: .94rem; }
.outlook-notice p { margin: .1rem 0 0; }
.outlook-notice .weather-icon { margin-top: .14rem; }

.st-key-panel_trend, .st-key-panel_hourly, .st-key-panel_compare,
.st-key-panel_report, [class*="st-key-panel_alert_"] {
  background: var(--muted-surface);
}

.alert-row {
  display: flex;
  gap: .45rem;
  align-items: center;
  flex-wrap: wrap;
}

.alert-row h3 {
  font-size: 1.19rem;
  line-height: 1.2;
  padding: 0;
  margin: 0 auto 0 0;
}

.st-key-panel_report { max-width: 55rem; }
.st-key-panel_report [data-testid="stMarkdownContainer"] { max-width: 70ch; }
.st-key-panel_report [data-testid="stMarkdownContainer"] h1 {
  font-family: inherit;
  font-size: clamp(1.9rem, 4.5vw, 3.1rem);
  letter-spacing: -.046em;
  font-weight: 500;
  line-height: 1.07;
}

.bulletin-edition {
  margin: 0;
  display: flex;
  gap: .45rem;
  align-items: center;
  font-weight: 680;
  font-size: .93rem;
}

@media (max-width: 760px) {
  .weather-hero {
    min-height: 20rem;
    background-image:
      linear-gradient(90deg, #071527f2, #0b1b31ab 51%, #0d1f3757),
      linear-gradient(0deg, #08152570, transparent 60%, var(--sky)),
      var(--city-photo, none);
    background-position: center, center, 59% center;
  }

  .metric-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}

@media (max-width: 540px) {
  .stMainBlockContainer { padding-top: 2.8rem; padding-inline: .95rem; }
  .st-key-masthead { column-gap: .5rem; }
  .mast strong { font-size: 1.4rem; }
  .mast small { max-width: 9rem; font-size: .73rem; }
  .insignia { scale: .84; margin-inline: -.22rem; }
  .statusline { column-gap: .55rem; }
  .status-source { border: 0; padding: 0; }
  [data-testid="stTabs"] [role="tablist"] { gap: .15rem; justify-content: space-between; }
  [data-testid="stTabs"] [role="tab"] { padding-inline: .23rem; }
  [data-testid="stTabs"] [role="tab"] p { font-size: .92rem; }
  .weather-hero { grid-template-columns: minmax(0, 1fr); padding: 1.13rem; gap: .93rem; }
  .hero-side { min-width: 0; }
  .hero-range { padding: .65rem .77rem; gap: .23rem; }
  .hero-range dt { font-size: .85rem; }
  .hero-range dd { font-size: .91rem; }
  .photo-caption { margin-top: .4rem; }
  .metric-grid { gap: .5rem; }
  .metric-tile { padding: .69rem .63rem .56rem; min-height: 7.9rem; }
  .insight-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .insight-grid > div:nth-child(3) { border-top: 1px solid var(--edge); }
}

@media (prefers-reduced-motion: no-preference) {
  .weather-hero { animation: forecast-arrive .36s ease-out both; }
  .metric-tile { transition: transform .16s ease, background-color .16s ease; }
  @keyframes forecast-arrive { from { opacity: .65; } to { opacity: 1; } }
}

@media (hover: hover) and (prefers-reduced-motion: no-preference) {
  .metric-tile:hover {
    background-color: color-mix(in srgb, currentColor 7%, transparent);
    transform: translateY(-2px);
  }
}

[data-testid="stTabs"] button:focus-visible,
.st-key-masthead button:focus-visible {
  outline: 2px solid currentColor;
  outline-offset: -3px;
}

.stMainBlockContainer {
  --edge: light-dark(#cad8ea, #1f2a44);
  --muted-surface: light-dark(#fff, #0f1629);
  font-family: Inter, "Segoe UI", sans-serif;
}
.metric-tile.rain_probability:has(.flat-estimate) {background:var(--muted-surface)}
.flat-estimate {color:light-dark(#495970,#b7c3d6)}
#copy-bulletin {font:inherit;color:inherit;background:var(--muted-surface);border:1px solid var(--edge);border-radius:.7rem;padding:.4rem .8rem;cursor:pointer}
#copy-status:not(:empty) {margin-inline:.5rem}
#copy-body:not([hidden]) {display:block;width:100%;min-height:7rem}
@media (forced-colors: active) {.chip,.metric-tile,.timeline .track {border:1px solid CanvasText}}
.metric-tile {gap:.45rem;padding:1rem;background:linear-gradient(150deg,color-mix(in srgb,var(--metric-color) 8%,var(--muted-surface)),var(--muted-surface) 70%);box-shadow:0 5px 16px #1017290d}
.metric-tile:hover {box-shadow:0 0 18px color-mix(in srgb,var(--metric-color) 18%,transparent)}
.metric-tile dt + dd,.hero-reading,.hero-range dd,.compare dd {font-family:ui-monospace,Consolas,monospace;font-variant-numeric:tabular-nums}
.expired .hero-reading {color:#becadd}
.chip {display:inline-block;padding:.2rem .55rem;font-weight:650;border-radius:2rem;font-size:.8rem;line-height:1.4;background:var(--muted-surface);border:1px solid var(--edge)}
.signal {
  display:block;width:100%;height:42px;mask-size:100% 100%;mask-repeat:no-repeat;
  background:light-dark(color-mix(in srgb,var(--metric-color) 55%,#13213a),var(--metric-color));
}
.instrument {width:64px;height:64px;display:grid;place-items:center;border-radius:50%;margin:.2rem 0;font:650 1.05rem ui-monospace,monospace}
.instrument span {background:var(--muted-surface);border-radius:50%;width:49px;height:49px;display:grid;place-items:center}
.bearing-arrow {display:block;font-size:2rem;line-height:1}
.wind_direction_deg .instrument {position:relative;width:85px;height:85px}
.wind_direction_deg .instrument span {width:77px;height:77px}
.instrument i {position:absolute;font:600 .65rem Inter,sans-serif}
.instrument .north {top:5px}.instrument .south {bottom:5px}
.instrument .east {right:6px}.instrument .west {left:6px}
.summary-grid {display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,17rem),1fr));gap:.8rem}
.summary-grid article,.compare,.timeline {border:1px solid var(--edge);border-radius:18px;background:var(--muted-surface);padding:1rem 1.2rem}
.summary-grid h3,.compare h3 {font-size:1.1rem;padding:0}
.summary-grid p,.compare dl {margin:.4rem 0}
.compare dl div {display:flex;justify-content:space-between;flex-wrap:wrap;gap:.25rem;border-top:1px solid var(--edge);padding:.45rem 0}
.compare dd {margin:0}.compare small {display:block;text-align:right}
.timeline .track {background:color-mix(in srgb,currentColor 9%,transparent);height:.65rem;border-radius:8px;margin:.25rem 0 .6rem}
.timeline i {display:block;height:100%;border-radius:8px}.timeline .axis {display:flex;justify-content:space-between}
@media(max-width:460px){.metric-grid,.insight-grid {grid-template-columns:1fr}.metric-tile{min-height:auto}.hero-range{background:#0a1c30eb}}
"""


def inject_styles():
    st.html(f"<style>{CSS}</style>")
