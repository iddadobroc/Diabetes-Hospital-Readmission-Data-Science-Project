"""Visual layer for the readmission app (v2). Drop next to app.py.

Every number shown here comes from the published model's own files (metrics.json,
config.json) and is passed in by app.py. Nothing is hard-coded or illustrative.
"""
import html

import gradio as gr

THEME = gr.themes.Soft(
    primary_hue=gr.themes.colors.teal,
    neutral_hue=gr.themes.colors.slate,
    radius_size=gr.themes.sizes.radius_lg,
).set(
    button_primary_background_fill="linear-gradient(135deg,#0f766e,#0e7490)",
    button_primary_background_fill_hover="linear-gradient(135deg,#115e59,#155e75)",
    # Calm field labels: plain dark text instead of the theme's coloured chips
    block_title_background_fill="transparent",
    block_title_background_fill_dark="transparent",
    block_title_text_color="*neutral_700",
    block_title_text_color_dark="*neutral_200",
    block_title_text_weight="600",
    block_title_padding="0",
    block_label_background_fill="transparent",
    block_label_background_fill_dark="transparent",
    block_label_text_color="*neutral_600",
    block_label_text_color_dark="*neutral_300",
)

# Colour is never the only signal: every tier also carries its name.
TIER_COLOR = {
    "High": ("#b91c1c", "#fef2f2"),
    "Medium": ("#b45309", "#fffbeb"),
    "Low": ("#0f766e", "#f0fdfa"),
}

CSS = """
/* min(..., 100%): never wider than the screen, so phones keep their width (a fixed
   max-width let the 14-column examples table stretch the page to 1,180 px). */
.gradio-container {max-width: min(1180px, 100%) !important; margin: auto;}
.hero {padding: 24px 28px; border-radius: 18px; color: #fff;
  background: linear-gradient(135deg,#0f172a,#0f766e);}
.hero h1 {font-size: 1.8rem; font-weight: 700; margin: 0 0 6px; color: #fff;}
.hero p {margin: 0; color: #fff !important; opacity: .92; max-width: 70ch;}
.hero h1 {color: #fff !important;}
.hero .pill {color: #fff !important; display:inline-block; margin: 12px 8px 0 0; padding: 3px 12px; font-size: .78rem;
  border-radius: 999px; background: #ffffff1f; border: 1px solid #ffffff55;}
.caveat {margin-top: 10px; padding: 10px 14px; border-radius: 12px; background: #fffbeb;
  border: 1px solid #fcd34d; color: #78350f; font-size: .92rem;}
.card {border-radius: 16px; padding: 20px 22px; border: 1px solid #e2e8f0; background: #fff;
  box-shadow: 0 3px 14px rgba(15,23,42,.06); color: #0f172a;}
.card .big {font-size: 2.8rem; font-weight: 800; line-height: 1; margin-top: 10px;}
.card .sub {color: #475569; margin-top: 6px; font-size: .95rem;}
.badge {display:inline-block; padding: 3px 12px; border-radius: 999px; font-weight: 700; font-size: .85rem;
  border: 1px solid currentColor;}
.meter {position: relative; height: 10px; border-radius: 99px; background: #e2e8f0; margin: 16px 0 4px;}
.meter > span {position:absolute; left:0; top:0; bottom:0; border-radius: 99px;}
.meter > i {position:absolute; top:-5px; width:2px; height:20px; background:#0f172a;}
.action {margin-top: 14px; padding: 10px 14px; border-radius: 12px; background:#f8fafc; border-left: 4px solid #0f766e;}
.why {margin: 12px 0 0; padding-left: 18px;}
.why li {margin: 3px 0;}
/* Dark mode: Gradio colours every element inside .prose with --body-text-color
   (near-white in dark mode), so the light boxes set their own text colour. */
.card {--body-text-color: #0f172a;}
.caveat {--body-text-color: #78350f;}
.flags {margin-top: 14px; padding: 10px 14px; border-radius: 12px; background: #fffbeb;
  border: 1px solid #fcd34d; color: #78350f; --body-text-color: #78350f; font-size: .9rem;}
.flags h4 {margin: 0 0 6px; font-size: .9rem; color: #78350f;}
.flags ul {margin: 0; padding-left: 18px;}
.flags li {margin: 3px 0;}
.flags details {margin: 0 0 6px;}
.flags summary {display: inline; cursor: pointer; list-style: none; font-size: .8rem;
  color: #92400e; text-decoration: underline dotted;}
.flags summary::-webkit-details-marker {display: none;}
.flags details[open] p {margin: 4px 0 6px; font-size: .8rem; font-weight: 400; color: #92400e;}
.scale {position: relative; height: 18px; font-size: .75rem; color: #475569;}
.scale span {position: absolute; top: 0; white-space: nowrap;}
.try-label {align-self: center; flex-grow: 0 !important; min-width: 120px !important;}
button:focus-visible, input:focus-visible {outline: 3px solid #22d3ee !important; outline-offset: 2px;}
"""

CAVEAT = (
    "<b>Read this first.</b> The score estimates an <i>observed</i> readmission outcome in "
    "1999-2008 US data. It does not show that extra follow-up causes fewer readmissions, and "
    "readmissions outside this network are recorded as &quot;no&quot;. It does not decide "
    "release or treatment: a clinician makes every call. More in the About tab."
)


def hero(version):
    return (
        '<div class="hero"><h1>Who needs a call after discharge?</h1>'
        "<p>Estimates the risk of an inpatient readmission within 30 days for diabetic "
        "patients and ranks discharges, so limited follow-up reaches those most likely to "
        "come back.</p>"
        f'<span class="pill">Model {html.escape(version)}</span>'
        '<span class="pill">Educational prototype</span>'
        '<span class="pill">Not a medical device</span></div>'
        f'<div class="caveat">{CAVEAT}</div>'
    )


def result_card(risk_str, tier, who, action, ratio, base_rate, shown, tier_rate,
                drivers, capped=False, max_shown=0.60, checks=None):
    """The answer card: only what is specific to this discharge.

    Text that is the same for every patient is not repeated here: the limits of the score
    are in the warning at the top of every tab and in the About tab; how the checks are
    chosen opens from the (i) next to "Worth a second look"; the values the form does not
    ask for are under the form.

    Args:
        risk_str: the risk as text ("12.3%" or "over 60%").
        tier, who, action: tier name, how the tier is defined (badge tooltip), example
            follow-up of the tier.
        ratio, base_rate: risk against the average test discharge (fractions).
        shown: the risk to draw, 0..1 (already capped).
        tier_rate: share of this tier's test discharges that were readmitted (or None).
        drivers: list of (text, raises_risk) for the 3 largest reasons.
        capped: True when the real risk is above `max_shown` (the ratio is then "over").
        max_shown: the top of the risk bar, the highest risk shown as a number (0.60).
        checks: list of (bold text, text) follow-up checks from the main reasons; the
            "Worth a second look" box is shown only when there is at least one.
    """
    fg, bg = TIER_COLOR.get(tier, TIER_COLOR["Low"])
    pct = min(100.0, 100 * shown / max_shown)
    base_pos = min(100.0, 100 * base_rate / max_shown)
    tier_line = (
        f"In the test data, {100 * tier_rate:.1f}% of {tier}-tier patients came back within 30 days."
        if tier_rate is not None else ""
    )
    why = "".join(
        f"<li>{html.escape(t)} — <b style=\"color:{'#b91c1c' if up else '#0f766e'}\">"
        f"{'raises' if up else 'lowers'} the risk</b></li>" for t, up in drivers
    )
    flags = ""
    if checks:
        items = "".join(f"<li><b>{html.escape(b)}</b>{html.escape(t)}</li>" for b, t in checks)
        flags = (
            '<div class="flags"><h4>Worth a second look</h4>'
            '<details><summary>ⓘ How are these chosen?</summary>'
            "<p>A check appears only when one of the 3 main reasons of this discharge raises the "
            "risk on the same topic. Follow-up checks, not treatment advice.</p></details>"
            f"<ul>{items}</ul></div>"
        )
    return (
        f'<div class="card"><span class="badge" title="{html.escape(tier)} tier = {html.escape(who)}" '
        f'style="color:{fg};background:{bg}">{tier} tier</span>'
        f'<div class="big" style="color:{fg}">{risk_str}</div>'
        f'<div class="sub">risk of readmission within 30 days, {"over " if capped else ""}'
        f"{ratio:.1f}x the average</div>"
        f'<div class="meter" role="img" aria-label="Risk on a bar from 0% to {100 * max_shown:.0f}%, '
        f'with a mark at the average discharge ({100 * base_rate:.1f}%)">'
        f'<span style="width:{pct:.1f}%;background:{fg}"></span><i style="left:{base_pos:.1f}%"></i></div>'
        f'<div class="scale"><span style="left:0">0%</span>'
        f'<span style="left:{base_pos:.1f}%;padding-left:4px">average {100 * base_rate:.1f}%</span>'
        f'<span style="right:0">{100 * max_shown:.0f}%</span></div>'
        f'<div class="sub" style="margin-top:8px">{tier_line}</div>'
        f'<div class="action"><b>Suggested follow-up</b><br>{html.escape(action)}</div>'
        f'<div class="sub" style="margin-top:12px"><b>Main reasons</b></div><ul class="why">{why}</ul>'
        + flags
        + "</div>"
    )
