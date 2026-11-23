# Fact Checker browser extension

Select a claim on any web page and check it against Wikipedia with our FEVER model.

## Install (Chrome or Edge, free, no store needed)
1. Open `chrome://extensions` (Edge: `edge://extensions`).
2. Turn on **Developer mode**.
3. Click **Load unpacked** and choose this `extension` folder.

## Use
- Select text on a page, right-click -> **Check facts**, or
- select text and click the extension icon, or type a claim into the popup.

The popup sends the text to the Hugging Face Space through Gradio's REST API
(`POST /gradio_api/call/verify`, then `GET /gradio_api/call/verify/<event_id>`). The Space address can be
changed under *Settings* in the popup. The first request after the Space has been idle can take up to a minute
(the free Space wakes up).
