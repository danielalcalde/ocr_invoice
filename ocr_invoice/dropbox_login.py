"""CLI helper to fetch Dropbox tokens and store them in ``.env``.

This module mirrors the standalone ``ocr_invoice_dropboxlogin.py`` script but
is packaged so it can be exposed as a console entry point.
"""

from __future__ import annotations

import json
import os
import webbrowser
from typing import Dict

import requests

ENV_PATH = ".env"


def load_env(filepath: str = ENV_PATH) -> Dict[str, str]:
    """Load key-value pairs from a dotenv-style file.

    Parameters
    ----------
    filepath : str, optional
        Location of the environment file. Defaults to ``.env`` next to the
        working directory.

    Returns
    -------
    dict[str, str]
        Mapping of keys to values parsed from the file. Missing files return an
        empty mapping.
    """

    env: Dict[str, str] = {}
    if os.path.exists(filepath):
        with open(filepath, "r", encoding="utf-8") as env_file:
            for line in env_file:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    key, value = line.split("=", 1)
                    env[key.strip()] = value.strip()
    return env


def save_env(env: Dict[str, str], filepath: str = ENV_PATH) -> None:
    """Persist key-value pairs back to disk.

    Parameters
    ----------
    env : dict[str, str]
        Mapping to write.
    filepath : str, optional
        Destination file path. Defaults to ``.env``.
    """

    with open(filepath, "w", encoding="utf-8") as env_file:
        for key, value in env.items():
            env_file.write(f"{key}={value}\n")


def get_access_code(app_key: str) -> str:
    """Open Dropbox OAuth consent and prompt for the returned code.

    Parameters
    ----------
    app_key : str
        Dropbox app key from the developer console.

    Returns
    -------
    str
        Authorization code pasted by the user after approving the app.
    """

    auth_url = (
        "https://www.dropbox.com/oauth2/authorize?"
        f"client_id={app_key}&response_type=code&token_access_type=offline"
    )
    print("🔗 Opening Dropbox authorization page:")
    print(auth_url)
    webbrowser.open(auth_url)
    return input("\n👉 Paste the access code here: ").strip()


def request_tokens(app_key: str, app_secret: str, access_code: str) -> dict:
    """Exchange an authorization code for access and refresh tokens.

    Parameters
    ----------
    app_key : str
        Dropbox app key.
    app_secret : str
        Dropbox app secret.
    access_code : str
        Authorization code obtained via :func:`get_access_code`.

    Returns
    -------
    dict
        Response payload from Dropbox containing ``access_token`` and possibly
        ``refresh_token``.
    """

    token_url = "https://api.dropboxapi.com/oauth2/token"
    data = {
        "code": access_code,
        "grant_type": "authorization_code",
    }
    print("🔄 Requesting tokens from Dropbox...")
    response = requests.post(token_url, data=data, auth=(app_key, app_secret))
    response.raise_for_status()
    return response.json()


def main() -> None:
    """Run the interactive Dropbox login helper."""

    env = load_env()

    app_key = env.get("DROPBOX_KEY")
    app_secret = env.get("DROPBOX_SECRET")
    if not app_key or not app_secret:
        print("❌ Missing DROPBOX_KEY or DROPBOX_SECRET in .env")
        return

    access_code = env.get("DROPBOX_ACCESS_CODE") or get_access_code(app_key)
    tokens = request_tokens(app_key, app_secret, access_code)

    access_token = tokens.get("access_token")
    refresh_token = tokens.get("refresh_token")

    if not refresh_token:
        print("⚠️ No refresh token returned. Make sure 'token_access_type=offline' was set.")
    else:
        env["DROPBOX_REFRESH_TOKEN"] = refresh_token

    if access_token:
        env["DROPBOX_ACCESS_TOKEN"] = access_token

    save_env(env)

    print("\n✅ Tokens saved to .env:")
    print(json.dumps(tokens, indent=2))


if __name__ == "__main__":
    main()
