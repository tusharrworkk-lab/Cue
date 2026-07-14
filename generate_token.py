"""
Helper to generate a LiveKit access token for local testing.
Usage:  python generate_token.py <room_name> <identity>
"""
import os
import sys
from datetime import datetime, timedelta, timezone

import jwt

LIVEKIT_API_KEY = os.getenv("LIVEKIT_API_KEY", "your-livekit-api-key")
LIVEKIT_API_SECRET = os.getenv("LIVEKIT_API_SECRET", "your-livekit-api-secret")

room = sys.argv[1] if len(sys.argv) > 1 else "test-room"
identity = sys.argv[2] if len(sys.argv) > 2 else "test-user"

now = datetime.now(timezone.utc)
exp = now + timedelta(hours=2)

token = jwt.encode(
    {
        "iss": LIVEKIT_API_KEY,
        "sub": identity,
        "exp": int(exp.timestamp()),
        "nbf": int(now.timestamp()),
        "metadata": '{"role": "user"}',
        "video": {
            "room": room,
            "roomJoin": True,
            "canPublish": True,
            "canSubscribe": True,
            "canPublishData": True,
        },
    },
    LIVEKIT_API_SECRET,
    algorithm="HS256",
)

print(f"\n🎫 LiveKit Token for room='{room}', identity='{identity}'\n")
print(token)
print("\nPaste this into the LiveKit Agents Playground → 'Token' field.\n")