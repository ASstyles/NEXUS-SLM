import subprocess
import requests

def get_token():
    proc = subprocess.Popen(
        ["git", "credential", "fill"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True
    )
    stdout, _ = proc.communicate(input="protocol=https\nhost=github.com\n")
    for line in stdout.splitlines():
        if line.startswith("password="):
            return line.split("=", 1)[1].strip()
    return None

def main():
    token = get_token()
    headers = {"User-Agent": "Python/NEXUS-SLM-Audit"}
    if token:
        headers["Authorization"] = f"token {token}"

    url = "https://api.github.com/repos/ASstyles/NEXUS-SLM/actions/runs"
    resp = requests.get(url, headers=headers, timeout=15)
    resp.raise_for_status()
    data = resp.json()
    runs = data.get("workflow_runs", [])
    if not runs:
        print("No workflow runs found.")
        return
    latest = runs[0]
    print(f"Latest Run ID: {latest['id']} | Status: {latest['status']} | Conclusion: {latest['conclusion']} | Commit: {latest['head_sha']}")

    # Query jobs for latest run
    jobs_url = str(latest["jobs_url"])
    if not jobs_url.startswith("https://"):
        raise ValueError(f"Blocked non-HTTPS jobs_url: {jobs_url}")
    jresp = requests.get(jobs_url, headers=headers, timeout=15)
    jresp.raise_for_status()
    jdata = jresp.json()
    for job in jdata.get("jobs", []):
        print(f"\n  Job: {job['name']} | Status: {job['status']} | Conclusion: {job['conclusion']}")
        for step in job.get("steps", []):
            status_str = step["status"]
            if step.get("conclusion"):
                status_str += f" ({step['conclusion']})"
            print(f"    - {step['name']}: {status_str}")

if __name__ == "__main__":
    main()
