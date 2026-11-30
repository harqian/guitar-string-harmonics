#!/bin/sh
# commit everything in this folder and push to the public repo. usage: sh commit_and_push.sh "what changed"
# the github token comes from the laptop's gh login (watermelon), fetched fresh on every push, never stored here
set -e
cd "$(dirname "$0")"
[ -n "$1" ] || { echo "usage: sh commit_and_push.sh \"message\""; exit 1; }
git add -A
git commit -q -m "$1

Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>" || echo "nothing new to commit"
TOKEN=$(sh ~/sleep-bot/brain/tools/wm.sh 'gh auth token' | tail -1)
git remote get-url origin >/dev/null 2>&1 || git remote add origin https://github.com/harqian/guitar-string-harmonics.git
git -c credential.helper= -c credential.helper="!f() { echo username=harqian; echo password=$TOKEN; }; f" push -q -u origin main
git log --oneline | head -1
