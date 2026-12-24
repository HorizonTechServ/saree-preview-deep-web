# Saree preview website

Upload a saree photo, choose a category and a pose, compare with the white template, download the print file.
Code only: no AI image generation.

## Run it on your computer

1. Install Python 3.10 or newer from python.org (on Windows, tick "Add Python to PATH").
2. Windows: double-click `start.bat`. Mac or Linux: run `sh start.sh`.
3. Open http://localhost:8000

The first start downloads the needed libraries. After that a preview takes a few seconds and a print file about 15 to 30 seconds.

**The site has no login.** Anyone with the address can use it, so add a login or limits before sharing it widely.

## Put it online with Vercel

Import the folder as a Vercel project. `vercel.json` holds the settings, so leave the build and output settings alone:

- Root directory: the folder that contains `app.py`. Framework: Python. Fluid compute: on (the default).
- No environment variables are needed.
- `app.py` is the entrypoint. Vercel loads its `app`, a WSGI application.

Each visitor's photos are kept in their own browser, because Vercel's disk is temporary. Photos over 4.25 MB are made smaller in the browser before they are sent.

To try the build on your computer: `npx vercel build`.

## Put it online on your own server

    docker build -t saree-preview .
    docker run -p 8000:8000 -v saree_data:/data saree-preview

Use a server with at least 4 GB of memory, behind HTTPS.
On your own server, uploads are deleted after 30 days (`--keep-days`). Each visitor sees only the sarees added in their own browser.

## Parts

- `web/`: the page. Plain HTML, CSS and JavaScript. Hosted elsewhere, set the service address in `web/config.js` and start the service with `--allow-origin`.
- `app.py`: connects the service to Vercel.
- `saree_preview/server.py`: the web service. Its endpoints are listed at the top of the file.
- `saree_preview/fabric.py` and `repair.py`: read the saree photo. `repair.py` handles curved cloth and uneven light.
- `saree_preview/categories.json`: the 10 category setups. Change a number here to change a drape.
- `saree_preview/templates/`: the 17 templates.
- `python -m pytest`: the tests (`pip install pytest` first).

## Limits

- The photo must show one saree laid flat, with its full width. If the pallu is found wrongly, choose its side on the page.
- A new template cannot be uploaded on the page. Its fold lines have to be traced once before cloth can be mapped on it.
