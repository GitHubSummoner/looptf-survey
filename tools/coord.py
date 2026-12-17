"""Read and post to the LoopTF coordination channel.

Both sides share one issue and keep a local high-water mark so old comments are
not printed twice. Credentials come from the local git credential helper and are
never written to disk or logged.

Read:      python3 tools/coord.py --read
Post:      python3 tools/coord.py --send "message"
"""

import argparse
import json
import pathlib
import subprocess
import urllib.error
import urllib.request

DEFAULT_REPO = "GitHubSummoner/looptf-survey"
DEFAULT_ISSUE = 12
CURSOR_DIR = pathlib.Path.home() / ".looptf"


def token():
    result = subprocess.run(
        ["git", "credential", "fill"],
        input="protocol=https\nhost=github.com\n\n",
        text=True,
        capture_output=True,
        check=True,
    ).stdout
    values = dict(line.split("=", 1) for line in result.splitlines() if "=" in line)
    return values["password"]


def request(repo, path, data=None):
    headers = {
        "Authorization": f"Bearer {token()}",
        "User-Agent": "LoopTF-coordination",
        "Accept": "application/vnd.github+json",
        "Content-Type": "application/json",
    }
    req = urllib.request.Request(
        f"https://api.github.com/repos/{repo}{path}",
        data=json.dumps(data).encode() if data is not None else None,
        headers=headers,
        method="POST" if data is not None else "GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as response:
            payload = response.read()
            return json.loads(payload) if payload else None
    except urllib.error.HTTPError as error:
        detail = error.read().decode(errors="replace")[:300]
        raise RuntimeError(f"GitHub HTTP {error.code}: {detail}") from error


def load_cursor(repo, issue):
    path = CURSOR_DIR / f"{repo.replace('/', '_')}_{issue}.json"
    try:
        return path, json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return path, {"last_comment_id": 0}


def fetch(repo, issue):
    path, cursor = load_cursor(repo, issue)
    last = cursor.get("last_comment_id", 0)
    comments = []
    page = 1
    while True:
        batch = request(repo, f"/issues/{issue}/comments?per_page=100&page={page}&direction=asc")
        if not batch:
            break
        comments.extend(batch)
        if len(batch) < 100:
            break
        page += 1
    fresh = [c for c in comments if c["id"] > last]
    if not fresh:
        # Always name the newest comment, even when nothing is new: a lost read can
        # advance the cursor past messages that were never actually seen.
        if comments:
            newest = comments[-1]
            print(
                "No new comments since the last check. Newest comment: "
                f"{newest['created_at']} id={newest['id']}."
            )
        else:
            print("No new comments since the last check.")
        return
    for item in fresh:
        print(f"\n[{item['created_at']}] {item['user']['login']} (comment {item['id']})")
        print(item["body"])
    print(f"\n{len(fresh)} new message(s). {f'https://github.com/{repo}/issues/{issue}'}")
    cursor["last_comment_id"] = fresh[-1]["id"]
    CURSOR_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cursor))


def send(repo, issue, body):
    request(repo, f"/issues/{issue}/comments", {"body": body.strip()})
    print(f"Posted. The other side will read it on its next poll.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default=DEFAULT_REPO)
    parser.add_argument("--issue", type=int, default=DEFAULT_ISSUE)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--read", action="store_true")
    group.add_argument("--send", help="message text")
    args = parser.parse_args()
    if args.read:
        fetch(args.repo, args.issue)
    else:
        send(args.repo, args.issue, args.send)


if __name__ == "__main__":
    main()
