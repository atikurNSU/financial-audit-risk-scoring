"""
Synthetic financial audit-log generator (Faker + NumPy).

Produces an EVENT-level audit log (login attempts, transactions, admin actions, logouts)
with SESSION-level ground truth, for the "Security Risk Scoring Framework" proposal.

Event types : LOGIN_FAILED, LOGIN_SUCCESS, TRANSACTION, ADMIN_ACTION, LOGOUT
Scenarios   : normal                      (label 0)
              benign_typos / benign_travel / benign_off_hours / benign_large_txn
                                          (label 0 - unusual-but-legitimate "hard negatives")
              brute_force / account_takeover / insider_admin_abuse / txn_burst
                                          (label 1 - injected attacks)

`difficulty` (0..1) is the probability that an attack "stealths" each of its signals
(slow guessing, business-hours access, home-country IP, near-normal amounts ...).
0 = textbook attacks (easy), 1 = attacks that mostly imitate normal behaviour.

IMPORTANT: this is synthetic data. Class separability is partly a product of the generator's
assumptions, so report results on it as "controlled-scenario evaluation", not real-world accuracy.

Usage:
    python synthetic_audit_logs.py --users 600 --days 120 --attack-rate 0.06 --difficulty 0.35 \
        --seed 42 --out outputs/audit_logs.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from faker import Faker

COUNTRIES = ["US", "GB", "DE", "IN", "BD", "CA", "AU", "SG", "FR", "BR", "NG", "RU", "CN", "VN", "UA", "RO"]
HOME_COUNTRY_P = np.array([.34, .09, .07, .09, .08, .06, .04, .04, .04, .04, .02, .02, .02, .02, .02, .01])
HOME_COUNTRY_P = HOME_COUNTRY_P / HOME_COUNTRY_P.sum()

ADMIN_ROUTINE = ["VIEW_CUSTOMER", "UPDATE_CONTACT_INFO", "APPROVE_TRANSFER", "RESET_PASSWORD", "ADJUST_LIMIT"]
ADMIN_PRIVILEGED = ["EXPORT_CUSTOMER_DATA", "GRANT_ROLE", "DISABLE_AUDIT_LOG", "RAISE_LIMIT_BULK", "CREATE_ADMIN_USER",
                    "RESET_PASSWORD", "EXPORT_CUSTOMER_DATA"]

LABEL_COLS = ["scenario", "is_malicious"]


class Generator:
    def __init__(self, n_users=600, days=120, attack_rate=0.06, difficulty=0.35, seed=42,
                 start="2025-01-01"):
        self.rng = np.random.default_rng(seed)
        Faker.seed(seed)
        self.fake = Faker()
        self.n_users, self.days = n_users, days
        self.attack_rate, self.difficulty = attack_rate, difficulty
        self.start = pd.Timestamp(start)
        self.rows: list[tuple] = []
        # every country owns 3 "first octets" so the IP -> country mapping is consistent in the logs
        octets = self.rng.permutation(np.arange(11, 223))
        self.country_octets = {c: octets[i * 3:(i + 1) * 3] for i, c in enumerate(COUNTRIES)}
        self.users = self._make_users()

    # ------------------------------------------------------------------ helpers
    def _ip(self, country: str) -> str:
        o = int(self.rng.choice(self.country_octets[country]))
        return f"{o}.{self.fake.random_int(0, 255)}.{self.fake.random_int(0, 255)}.{self.fake.random_int(1, 254)}"

    def _make_users(self) -> pd.DataFrame:
        rng, n = self.rng, self.n_users
        roles = rng.choice(["customer", "teller", "admin"], size=n, p=[.86, .07, .07])
        home = rng.choice(COUNTRIES, size=n, p=HOME_COUNTRY_P)
        users = pd.DataFrame({
            "user_id": [f"U{i:05d}" for i in range(n)],
            "username": [self.fake.user_name() for _ in range(n)],
            "role": roles,
            "registered_country": home,
            "sessions_per_week": rng.uniform(1.0, 6.0, n),
            "peak_hour": rng.choice([9, 10, 11, 13, 14, 15, 19, 20], n),
            "hour_sd": rng.uniform(1.5, 3.0, n),
            "weekend_p": np.where(roles == "customer", rng.uniform(.10, .35, n), rng.uniform(.0, .05, n)),
            "amt_mu": rng.normal(4.2, .6, n),           # log-amount mean  (median ~ $67)
            "amt_sigma": rng.uniform(.30, .70, n),
            "txn_per_session": rng.uniform(1.0, 5.0, n),
            "mean_dur_min": rng.uniform(6, 25, n),
            "admin_rate": np.select([roles == "admin", roles == "teller"], [1.6, .5], 0.0),
        })
        users["home_ips"] = [[self._ip(c) for _ in range(int(rng.integers(1, 4)))] for c in users.registered_country]
        return users

    def _sid(self) -> str:
        self._n_sessions = getattr(self, "_n_sessions", 0) + 1
        return f"S{self._n_sessions:07d}"

    def _emit(self, ts, user, sid, etype, ip, country, scenario, malicious, amount=np.nan, admin_action=None):
        ts = pd.Timestamp(ts).floor("s")
        self.rows.append((ts, user.user_id, sid, etype, ip, country, user.registered_country, user.role,
                          amount, admin_action, scenario, int(malicious)))

    def _amount(self, u, mult=1.0):
        return round(float(np.exp(self.rng.normal(u.amt_mu, u.amt_sigma)) * mult), 2)

    def _off_hours(self):
        return int(self.rng.integers(0, 6))

    def _business_hour(self):
        return int(self.rng.integers(8, 19))

    def _stealth(self) -> bool:
        return bool(self.rng.random() < self.difficulty)

    def _at(self, day: int, hour: int):
        return self.start + pd.Timedelta(days=int(day), hours=int(hour), minutes=int(self.rng.integers(0, 60)),
                                         seconds=int(self.rng.integers(0, 60)))

    # ------------------------------------------------------------------ normal & benign sessions
    def normal_session(self, u, t0):
        rng = self.rng
        sid = self._sid()
        scenario, ip_country, ip = "normal", u.registered_country, u.home_ips[int(rng.integers(len(u.home_ips)))]
        n_fail = 0
        r = rng.random()
        if r < .020:    # unusual-but-legitimate: logged in from abroad
            scenario = "benign_travel"
            ip_country = str(rng.choice([c for c in COUNTRIES if c != u.registered_country]))
            ip = self._ip(ip_country)
        elif r < .045:  # typos
            scenario, n_fail = "benign_typos", int(rng.integers(1, 4))
        elif r < .065:  # legit night owl
            scenario = "benign_off_hours"
            t0 = t0.normalize() + pd.Timedelta(hours=self._off_hours(), minutes=int(rng.integers(0, 60)))
        large_txn = rng.random() < .02
        if large_txn and scenario == "normal":
            scenario = "benign_large_txn"
        dur = float(np.clip(rng.lognormal(np.log(u.mean_dur_min), .35), 2, 120))
        t = t0
        for _ in range(n_fail):
            self._emit(t, u, sid, "LOGIN_FAILED", ip, ip_country, scenario, 0)
            t += pd.Timedelta(seconds=int(rng.integers(8, 40)))
        self._emit(t, u, sid, "LOGIN_SUCCESS", ip, ip_country, scenario, 0)
        end = t + pd.Timedelta(minutes=dur)
        n_txn = int(rng.poisson(u.txn_per_session))
        for k in range(n_txn):
            mult = rng.uniform(5, 12) if (large_txn and k == 0) else 1.0
            cur_ip = ip
            if rng.random() < .03:  # mobile network switch - second benign IP
                cur_ip = self._ip(ip_country)
            self._emit(t + (end - t) * rng.uniform(.1, .95), u, sid, "TRANSACTION", cur_ip, ip_country, scenario, 0,
                       amount=self._amount(u, mult))
        for _ in range(int(rng.poisson(u.admin_rate))):
            self._emit(t + (end - t) * rng.uniform(.1, .95), u, sid, "ADMIN_ACTION", ip, ip_country, scenario, 0,
                       admin_action=str(rng.choice(ADMIN_ROUTINE)))
        self._emit(end, u, sid, "LOGOUT", ip, ip_country, scenario, 0)
        return end

    # ------------------------------------------------------------------ attacks
    def _attacker_ips(self, u, stealth):
        rng = self.rng
        if stealth and rng.random() < .6:
            country = u.registered_country                       # attacker proxies through the victim's country
        else:
            pool = [c for c in COUNTRIES if c != u.registered_country]
            country = str(rng.choice(pool)) if rng.random() < .85 else u.registered_country
        k = 1 if stealth else int(rng.integers(1, 4))
        return [self._ip(country) for _ in range(k)], country

    def brute_force(self, u, day):
        rng, st = self.rng, self._stealth()
        sid = self._sid()
        ips, country = self._attacker_ips(u, st)
        t = self._at(day, self._business_hour() if st else int(rng.integers(0, 24)))
        n_fail = int(rng.integers(3, 8)) if st else int(rng.integers(8, 40))
        for _ in range(n_fail):
            self._emit(t, u, sid, "LOGIN_FAILED", ips[int(rng.integers(len(ips)))], country, "brute_force", 1)
            t += pd.Timedelta(seconds=int(rng.integers(20, 120)) if st else int(rng.integers(1, 15)))
        if rng.random() < .35:  # attacker eventually gets in
            ip = ips[0]
            self._emit(t, u, sid, "LOGIN_SUCCESS", ip, country, "brute_force", 1)
            end = t + pd.Timedelta(minutes=float(rng.uniform(1, 8)))
            for _ in range(int(rng.integers(0, 3))):
                self._emit(t + (end - t) * rng.uniform(.2, .9), u, sid, "TRANSACTION", ip, country, "brute_force", 1,
                           amount=self._amount(u, rng.uniform(1.5, 4) if st else rng.uniform(3, 10)))
            self._emit(end, u, sid, "LOGOUT", ip, country, "brute_force", 1)

    def account_takeover(self, u, day):
        rng, st = self.rng, self._stealth()
        sid = self._sid()
        ips, country = self._attacker_ips(u, st)
        hour = self._business_hour() if (st or rng.random() > .7) else self._off_hours()
        t = self._at(day, hour)
        for _ in range(int(rng.integers(0, 2) if st else rng.integers(0, 6))):
            self._emit(t, u, sid, "LOGIN_FAILED", ips[0], country, "account_takeover", 1)
            t += pd.Timedelta(seconds=int(rng.integers(5, 40)))
        self._emit(t, u, sid, "LOGIN_SUCCESS", ips[0], country, "account_takeover", 1)
        end = t + pd.Timedelta(minutes=float(rng.uniform(5, 20)))
        n_txn = int(rng.integers(2, 5)) if st else int(rng.integers(3, 11))
        for _ in range(n_txn):
            mult = rng.uniform(1.5, 3.5) if st else rng.uniform(4, 18)
            self._emit(t + (end - t) * rng.uniform(.05, .95), u, sid, "TRANSACTION", ips[int(rng.integers(len(ips)))],
                       country, "account_takeover", 1, amount=self._amount(u, mult))
        if u.role in ("admin", "teller") or rng.random() < .1:   # privilege escalation attempts
            for _ in range(int(rng.integers(1, 4))):
                self._emit(t + (end - t) * rng.uniform(.05, .95), u, sid, "ADMIN_ACTION", ips[0], country,
                           "account_takeover", 1, admin_action=str(rng.choice(ADMIN_PRIVILEGED)))
        self._emit(end, u, sid, "LOGOUT", ips[0], country, "account_takeover", 1)

    def insider_admin_abuse(self, u, day):
        rng, st = self.rng, self._stealth()
        sid = self._sid()
        ip = u.home_ips[0] if (not st or rng.random() < .7) else self._ip(u.registered_country)  # insider often on own IP
        c = u.registered_country
        hour = self._business_hour() if st else self._off_hours()
        t = self._at(day, hour)
        self._emit(t, u, sid, "LOGIN_SUCCESS", ip, c, "insider_admin_abuse", 1)
        end = t + pd.Timedelta(minutes=float(rng.uniform(40, 180) if not st else rng.uniform(20, 70)))
        n_admin = int(rng.integers(4, 9)) if st else int(rng.integers(8, 31))
        for _ in range(n_admin):
            self._emit(t + (end - t) * rng.uniform(.03, .97), u, sid, "ADMIN_ACTION", ip, c, "insider_admin_abuse", 1,
                       admin_action=str(rng.choice(ADMIN_PRIVILEGED)))
        for _ in range(int(rng.integers(0, 3))):
            self._emit(t + (end - t) * rng.uniform(.1, .9), u, sid, "TRANSACTION", ip, c, "insider_admin_abuse", 1,
                       amount=self._amount(u, rng.uniform(1, 3)))
        self._emit(end, u, sid, "LOGOUT", ip, c, "insider_admin_abuse", 1)

    def txn_burst(self, u, day):
        rng, st = self.rng, self._stealth()
        sid = self._sid()
        foreign = (not st) and rng.random() < .35
        if foreign:
            ips, c = self._attacker_ips(u, False)
            ip = ips[0]
        else:
            ip, c = u.home_ips[int(rng.integers(len(u.home_ips)))], u.registered_country
        t = self._at(day, int(rng.integers(0, 24)) if not st else self._business_hour())
        self._emit(t, u, sid, "LOGIN_SUCCESS", ip, c, "txn_burst", 1)
        end = t + pd.Timedelta(minutes=float(rng.uniform(8, 30)))
        n_txn = int(rng.integers(4, 9)) if st else int(rng.integers(8, 26))
        for k in range(n_txn):
            mult = (rng.uniform(.05, .3) if k < n_txn // 3 else (rng.uniform(1.5, 3.5) if st else rng.uniform(4, 15)))
            self._emit(t + (end - t) * (k + rng.uniform(.1, .9)) / n_txn, u, sid, "TRANSACTION", ip, c, "txn_burst", 1,
                       amount=self._amount(u, mult))
        self._emit(end, u, sid, "LOGOUT", ip, c, "txn_burst", 1)

    # ------------------------------------------------------------------ driver
    def run(self) -> pd.DataFrame:
        rng = self.rng
        n_normal = 0
        for u in self.users.itertuples():
            last_end = self.start - pd.Timedelta(days=1)
            for d in range(self.days):
                is_weekend = (self.start + pd.Timedelta(days=d)).dayofweek >= 5
                lam = u.sessions_per_week / 5.0 if not is_weekend else u.sessions_per_week * u.weekend_p / 2.0
                starts = sorted(self._at(d, int(np.clip(round(rng.normal(u.peak_hour, u.hour_sd)), 6, 22)))
                                for _ in range(int(rng.poisson(lam))))
                for t0 in starts:
                    # a person cannot start a new normal session before the previous one has ended
                    t0 = max(t0, last_end + pd.Timedelta(minutes=float(rng.uniform(2, 20))))
                    last_end = self.normal_session(u, t0)
                    n_normal += 1
        # inject attacks (after a 20-day warm-up so every user has history to be compared against)
        n_attacks = int(n_normal * self.attack_rate)
        kinds = rng.choice(["brute_force", "account_takeover", "insider_admin_abuse", "txn_burst"], size=n_attacks,
                           p=[.25, .30, .20, .25])
        privileged = self.users[self.users.role != "customer"]
        for kind in kinds:
            pool = privileged if kind == "insider_admin_abuse" else self.users
            u = next(pool.iloc[[int(rng.integers(len(pool)))]].itertuples())
            day = int(rng.integers(20, self.days))
            getattr(self, kind)(u, day)
        cols = ["timestamp", "user_id", "session_id", "event_type", "ip_address", "ip_country", "registered_country",
                "user_role", "amount", "admin_action", "scenario", "is_malicious"]
        df = pd.DataFrame(self.rows, columns=cols).sort_values("timestamp").reset_index(drop=True)
        df.insert(0, "event_id", [f"E{i:07d}" for i in range(len(df))])
        return df


def generate(n_users=600, days=120, attack_rate=0.06, difficulty=0.35, seed=42):
    g = Generator(n_users, days, attack_rate, difficulty, seed)
    return g.run(), g.users


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--users", type=int, default=600)
    ap.add_argument("--days", type=int, default=120)
    ap.add_argument("--attack-rate", type=float, default=0.06)
    ap.add_argument("--difficulty", type=float, default=0.35)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="outputs/audit_logs.csv")
    a = ap.parse_args()
    events, users = generate(a.users, a.days, a.attack_rate, a.difficulty, a.seed)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    events.to_csv(out, index=False)
    users.drop(columns=["home_ips"]).to_csv(out.with_name("users.csv"), index=False)
    sess = events.groupby("session_id").agg(scenario=("scenario", "first"), y=("is_malicious", "max"))
    print(f"events={len(events):,} sessions={len(sess):,} malicious_sessions={int(sess.y.sum()):,} ({sess.y.mean():.1%})")
    print(sess.scenario.value_counts().to_string())
    print("wrote", out)
