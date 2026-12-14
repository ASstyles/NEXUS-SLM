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

    # Get latest run
    url = "https://api.github.com/repos/ASstyles/NEXUS-SLM/actions/runs"
    resp = requests.get(url, headers=headers, timeout=15)
    resp.raise_for_status()
    runs = resp.json().get("workflow_runs", [])
    latest_run = runs[0]
    run_id = latest_run["id"]
    print(f"Latest Run ID: {run_id} ({latest_run['head_sha'][:7]}) Status: {latest_run['status']} Conclusion: {latest_run['conclusion']}")

    # Get container job
    jobs_url = str(latest_run["jobs_url"])
    if not jobs_url.startswith("https://"):
        raise ValueError(f"Blocked non-HTTPS jobs_url: {jobs_url}")
    jresp = requests.get(jobs_url, headers=headers, timeout=15)
    jresp.raise_for_status()
    jobs = jresp.json()["jobs"]
    container_job = [j for j in jobs if "Container" in j["name"]][0]
    job_id = container_job["id"]
    print(f"Container Job ID: {job_id} Status: {container_job['status']} Conclusion: {container_job['conclusion']}")

    try:
        lresp = requests.get(
            f"https://api.github.com/repos/ASstyles/NEXUS-SLM/actions/jobs/{job_id}/logs",
            headers=headers,
            timeout=20,
        )
        lresp.raise_for_status()
        print("\n--- RECENT LOG LINES ---")
        for line in lresp.text.splitlines()[-40:]:
            print(line)
    except Exception as e:
        print(f"Could not retrieve logs: {e}")

if __name__ == "__main__":
    main()
