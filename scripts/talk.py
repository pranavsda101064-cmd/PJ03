"""Push to talk against the brain node on this laptop."""

from __future__ import annotations

import argparse
import json

import httpx

from common.config import load_network


def main(argv: list[str] | None = None) -> int:
    network = load_network()
    parser = argparse.ArgumentParser(description="PJ03 push to talk")
    parser.add_argument("--seconds", type=float, default=6.0)
    parser.add_argument("--url", default=f"http://127.0.0.1:{network.brain.port}")
    parser.add_argument("--token", default=network.auth_token)
    args = parser.parse_args(argv)

    headers = {"Authorization": f"Bearer {args.token}"}
    try:
        response = httpx.post(
            args.url.rstrip("/") + "/listen",
            headers=headers,
            json={"seconds": args.seconds},
            timeout=args.seconds + 180.0,
        )
        response.raise_for_status()
    except Exception as exc:
        print(f"listen failed: {exc}")
        return 1
    payload = response.json()
    transcripts = " ".join(item.get("text", "") for item in payload.get("transcripts", []))
    print(json.dumps(payload, indent=2))
    if not transcripts:
        print("No speech detected. Check the microphone mute and input level.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
