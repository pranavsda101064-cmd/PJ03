"""Ask the brain a text question from the command line."""

from __future__ import annotations

import argparse
import json

import httpx

from common.config import load_network


def main(argv: list[str] | None = None) -> int:
    network = load_network()
    parser = argparse.ArgumentParser(description="Ask PJ03 a text question")
    parser.add_argument("text")
    parser.add_argument("--speak", action="store_true")
    parser.add_argument("--url", default=f"http://127.0.0.1:{network.brain.port}")
    parser.add_argument("--token", default=network.auth_token)
    args = parser.parse_args(argv)

    headers = {"Authorization": f"Bearer {args.token}"}
    try:
        response = httpx.post(
            args.url.rstrip("/") + "/chat",
            headers=headers,
            json={"text": args.text, "speak": args.speak},
            timeout=180.0,
        )
        response.raise_for_status()
    except Exception as exc:
        print(f"request failed: {exc}")
        return 1
    print(json.dumps(response.json(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
