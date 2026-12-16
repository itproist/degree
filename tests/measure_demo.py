"""Локальный замер HTTP-ответов каждого места показа."""

import platform
import re
from math import ceil
from statistics import median
from time import perf_counter_ns
from urllib.parse import urlencode

from test_demo import event_order, page_at, serve


def main():
    football = urlencode({"sport": "Футбол"})
    tournament = urlencode({"sport": "Футбол", "tournament": "Северная футбольная лига"})
    routes = {
        "Главная": "",
        "Вид спорта": f"sport?{football}",
        "Турнир": f"tournament?{tournament}",
        "Live": "live",
        "Карточка": "event?event=football-1",
    }
    print(platform.platform(), platform.processor(), platform.python_version())
    with serve("--at", "2026-12-16T20:31:00+03:00") as url:
        for label, route in routes.items():
            page = page_at(url, route)
            samples = []
            for _ in range(50):
                start = perf_counter_ns()
                page_at(url, route)
                samples.append((perf_counter_ns() - start) / 1e6)
            counts = re.search(r"Допущено (\d+)\s+из (\d+) карточек", page)
            print(label, f"вход {counts[2]}, кандидаты {counts[1]}, "
                  f"выдача {len(event_order(page, 'context'))}, "
                  f"p50 {median(samples):.2f} мс, p95 {sorted(samples)[ceil(len(samples)*.95)-1]:.2f} мс")


if __name__ == "__main__":
    main()
