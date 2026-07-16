"""Unit test for text_sanitizer."""
import sys
sys.path.insert(0, r'D:/bulbulv3voiceagent')
from text_sanitizer import sanitize, sanitize_stream

cases = [
    # URL cases
    ('check https://example.com/path?q=1 out', 'check out'),
    ('visit www.something.com today', 'visit today'),
    ('file at foo.com/path/file.pdf', 'file at'),
    ('open gmail.com', 'open'),
    # Angle bracket placeholders
    ('the value is <_> here', 'the value is here'),
    ('output: <function foo>', 'output:'),
    # Square brackets
    ('result [object Object] returned', 'result returned'),
    ('array [1, 2, 3]', 'array'),
    # Curly braces
    ('config {"key": "val"} done', 'config done'),
    # File paths (use forward slashes to avoid Python escape confusion)
    ('open C:/Users/test.py now', 'open now'),
    ('./script.sh runs', 'runs'),
    ('see /home/user/file.pdf', 'see'),
    ('config.json loaded', 'loaded'),
    ('see .env file', 'see file'),
    # Markdown
    ('this is **bold** text', 'this is text'),
    ('# heading here', 'heading here'),
    ('use `code` here', 'use here'),
    ('```block``` too', 'too'),
    # Operators
    ('x == 5 here', 'x 5 here'),
    ('foo -> bar baz', 'foo bar baz'),
    ('a != b now', 'a b now'),
    # Email
    ('mail me at foo@bar.com today', 'mail me at today'),
    # Hashtag
    ('cool #trending now', 'cool now'),
    # Mixed
    ('check <_> at https://x.com', 'check at'),
    # Pass-throughs (should be unchanged or near-unchanged)
    ('Hello दोस्तों, kaise ho?', 'Hello दोस्तों, kaise ho?'),
    ('yaar this is great!', 'yaar this is great!'),
    ('ek dum solid', 'ek dum solid'),
]

failed = 0
for inp, expected in cases:
    out = sanitize(inp)
    ok = out == expected
    status = 'OK  ' if ok else 'FAIL'
    print(f'  {status}  in={inp!r:55}  out={out!r:35}  exp={expected!r}')
    if not ok:
        failed += 1

print(f'\n{len(cases)-failed}/{len(cases)} passed')
sys.exit(0 if failed == 0 else 1)