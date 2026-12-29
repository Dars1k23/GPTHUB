"""Read a three-hour GPTHUB snapshot through the local Grafana API."""

import json
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import ProxyHandler, Request, build_opener


def main():
    env = Path(__file__).resolve().parents[1] / ".env"
    token = ""
    for line in env.read_text().splitlines():
        key, _, value = line.partition("=")
        if key.strip() == "GRAFANA_SERVICE_ACCOUNT_TOKEN":
            token = value.strip().strip("'\"")
    if not token:
        raise SystemExit("В .env отсутствует GRAFANA_SERVICE_ACCOUNT_TOKEN")

    client = build_opener(ProxyHandler({}))
    url = "http://127.0.0.1:3001/api/datasources/proxy/uid/gpthub-prometheus/api/v1/query"
    headers = {"Authorization": "Bearer " + token}
    queries = {
        "checks": 'probe_success{job="health"}',
        "failed_checks_3h": 'sum_over_time((1 - probe_success{job="health"})[3h:15s])',
        "samples_3h": 'count_over_time(probe_success{job="health"}[3h])',
        "scrape_failures": "up == 0",
        "alerts": 'ALERTS{alertstate="firing"}',
        "alerts_3h": 'max_over_time(ALERTS{alertstate="firing"}[3h])',
        "cpu_pct": "gpthub:host:cpu_percent",
        "cpu_peak_pct": "max_over_time(gpthub:host:cpu_percent[3h])",
        "ram_pct": "gpthub:host:memory_percent",
        "ram_peak_pct": "max_over_time(gpthub:host:memory_percent[3h])",
        "disk_pct": "max(gpthub:host:disk_percent)",
        "service_ram_mib": 'sum by (service) (container_memory_working_set_bytes{project="gpthub",service!=""}) / 1048576',
        "service_cpu_pct": '100 * sum by (service) (rate(container_cpu_usage_seconds_total{project="gpthub",service!=""}[2m]))',
    }
    snapshot = {}
    for name, expr in queries.items():
        request = Request(url + "?" + urlencode({"query": expr}), headers=headers)
        with client.open(request, timeout=5) as response:
            rows = json.load(response)["data"]["result"]
        snapshot[name] = {
            "/".join(row["metric"][k] for k in ("alertname", "check", "service", "instance")
                     if k in row["metric"]) or "host": round(float(row["value"][1]), 2)
            for row in rows
        }
    print(json.dumps(snapshot, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    try:
        main()
    except HTTPError as error:
        raise SystemExit(f"Grafana вернула HTTP {error.code}") from None
    except (URLError, TimeoutError, OSError):
        raise SystemExit("Нет доступа к локальной Grafana или файлу .env") from None
