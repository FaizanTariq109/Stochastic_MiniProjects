import json
import numpy as np
import pandas as pd
from scipy.stats import kstest
from src.config import ROOT
from src.queue.models import mmc,optimize
from src.queue.simulation import replicate


def train():
    data=pd.read_parquet(ROOT/"data/processed/airport_samples.parquet")
    arrival=data[data.series=="arrival time interval"].value_native.to_numpy()
    # One native unit = one second is an explicit scenario assumption, not source metadata.
    lam=60/arrival.mean();mu=4.;c=6
    simulation=replicate(lam,mu,c,replications=12,horizon=600,warmup=120)
    first=simulation.pop("first_run")
    first["customers"].to_parquet(ROOT/"artifacts/queue/customers.parquet",index=False)
    first["events"].to_parquet(ROOT/"artifacts/queue/events.parquet",index=False)
    result={"observed_intervals":len(arrival),"mean_native_interval":float(arrival.mean()),
            "arrival_cv":float(arrival.std(ddof=1)/arrival.mean()),
            "arrival_exponential_ks_statistic":float(kstest(arrival,"expon",args=(0,arrival.mean())).statistic),
            "native_unit_seconds_ASSUMED":1.,"lambda_per_minute_scenario":lam,
            "mu_per_minute_ASSUMED":mu,"servers":c,"analytic":mmc(lam,mu,c),
            "simulation_exponential":simulation,"optimizer_target_minutes":1.,
            "smallest_c_for_target":optimize(lam,mu,1.),
            "limitations":"Observed arrival-interval shape, native time unit ASSUMED seconds. Service rate ASSUMED. No stage/session mapping, independence evidence or matched real waits. Simulation and Erlang C are scenario outputs; KS with fitted mean is diagnostic only, no exact p-value."}
    (ROOT/"artifacts/queue/results.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    return result
