# Style Guide

glassformer is a short book about a minimal transformer. Its look is plain:
a dark or light ground, one violet accent, and the colors of the mark as the
only ornament. The app keeps Streamlit's default theme, except that links and
controls take the accent and the sidebar a faint tint of it. This guide covers
what we draw ourselves: the mark, the social preview, and diagrams.

## The Name

Write the name in lowercase, **glassformer**, in running text and next to the
mark.

## The Mark

The mark is a square pane that holds the attention mask of a decoder-only
model: a lower triangle of cells, one hue per row, each cell fading as it gets
farther from the diagonal. A frame in the middle cell's blue-violet runs
along the pane's edge.

- [glassformer-mark.svg](glassformer-mark.svg) is the full mark, with 5 by 5
  cells. Use it at every size, small ones included.
- [glassformer-mark-small.svg](glassformer-mark-small.svg) cuts the cells to
  3 by 3. It's an alternative for a small size, such as a browser tab, picked
  case by case.
- [glassformer-lockup.svg](glassformer-lockup.svg) sets the name beside the
  mark, in Inter at weight 700 with tracking of -0.03em, drawn as outlines so
  that it needs no font. The app's sidebar shows it.
- [glassformer-favicon.png](glassformer-favicon.png) is the full mark at 64 by
  64 px with the dark pane, for the browser tab. Every browser shows a PNG
  favicon, and not every browser shows an SVG one.
- All three files switch the pane with the reader's color scheme: `#30363d` on
  light pages, and `#0d1117` on dark pages or when the scheme is unknown.
  The lockup's name switches the same way, between the light and dark `ink`.
- Safari ignores the switch inside an image and always shows the dark colors.
- Never recolor the mark beyond these two panes, and never draw it without its
  frame.
- The mark is under no open license. See the License section of the
  [README](../../README.md).

## Color

Contrast ratios are against `bg`.

| Token | Light | Dark | Use |
| --- | --- | --- | --- |
| `bg` | `#ffffff` | `#0d1117` | The ground. |
| `ink` | `#1f2328` | `#e6edf3` | Text and headings: 15.8:1 and 16.0:1. |
| `muted` | `#59636e` | `#9198a1` | Secondary text, and lines and boxes in diagrams: 6.1:1 and 6.5:1. |
| `accent` | `#5366c0` | `#7a90ee` | Links and highlights: 5.2:1 and 6.4:1. |

The dark `accent` is the mark's frame. The light one is the same violet,
darkened so that link text on white passes 4.5:1.

The mark's cells use five colors, cyan to violet: `#4fd1e0`, `#5fb0ea`,
`#7a90ee`, `#9277e6`, and `#a663d8`. Outside the mark, use them only for
up to five things in order, such as token positions in a diagram, first to
last.

Charts that show a size, such as attention weights, use one cyan ramp:
`#b8e6f0`, `#7fcde0`, `#4fb3cc`, `#2f98b3`, and `#1f7f99`, from small to large
on light pages. On dark pages, reverse it, so a larger value is lighter.
Colors for charts with several series are not set yet.

## Type

- Set text and headings in [Inter](https://rsms.me/inter/). Headings use
  weight 700 with tracking of -0.03em, and body text uses weight 400.
- Set code and tokens in [JetBrains Mono](https://www.jetbrains.com/lp/mono/).

## The Social Preview

[social-preview.png](social-preview.png) is 1280 by 640: the mark, the name,
and the subtitle "Transformer Essentials" on the dark ground. Upload it in
the repository's settings on GitHub, under General, then Social preview.
Telegram, LinkedIn, and other sites show it when someone shares a link to the
repository.

Its source is [social-preview.html](social-preview.html). To render it
again, run this from the repository's root, with Chrome installed:

```sh
"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --headless \
  --hide-scrollbars --force-device-scale-factor=1 --virtual-time-budget=8000 \
  --window-size=1280,640 --screenshot="$PWD/docs/design/social-preview.png" \
  "file://$PWD/docs/design/social-preview.html"
```

## Where the Values Live

Some of these values are copied into other files. When one changes here,
change it there too:

- the three mark files, which hold the frame, pane, and cell colors, and the
  lockup's `ink`;
- `apps/streamlit/design.py`, which holds both panes and both `ink` colors for
  the app's copies;
- `apps/streamlit/.streamlit/config.toml`, which holds both accents and
  the sidebar's tints;
- `social-preview.html`, which holds the mark and the dark `bg`, `ink`, and
  `muted`, and the PNG rendered from it;
- `glassformer-favicon.png`, rendered from the mark.

To render the favicon again, run this from the repository's root:

```sh
"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --headless \
  --hide-scrollbars --force-device-scale-factor=1 --window-size=64,64 \
  --blink-settings=preferredColorScheme=0 \
  --screenshot="$PWD/docs/design/glassformer-favicon.png" \
  "file://$PWD/docs/design/glassformer-mark.svg"
```
