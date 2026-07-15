import sys, io
if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8")
import socket
hosts = ["api.deepgram.com", "api.sarvam.ai", "api.openai.com", "livekit.cloud", "huggingface.co", "generativelanguage.googleapis.com"]
for host in hosts:
    try:
        ip = socket.gethostbyname(host)
        print(f"  OK   {host} -> {ip}")
    except Exception as e:
        print(f"  FAIL {host}: {type(e).__name__}: {e}")
print("\nSystem DNS servers:")
import subprocess
try:
    out = subprocess.check_output(["powershell", "-Command", "Get-DnsClientServerAddress -AddressFamily IPv4 | Select-Object -ExpandProperty ServerAddresses"], text=True)
    print(out)
except Exception as e:
    print(f"Could not read: {e}")