"""FCFS simulation; cohort waits drain, time averages stop at observation end."""
import numpy as np
import pandas as pd
import simpy
from scipy.stats import t
from src.queue.models import mmc


def simulate(arrival: float,service: float,servers: int,seed=4032,horizon=240.,warmup=60.,
             intervals=None) -> dict:
    mmc(arrival,service,servers) # validate inputs, allow finite unstable scenario
    if not np.isfinite(horizon) or not np.isfinite(warmup) or horizon<=0 or warmup<0:
        raise ValueError("Finite positive horizon/nonnegative warm-up required")
    rng=np.random.default_rng(seed)
    env=simpy.Environment();resource=simpy.Resource(env,capacity=servers)
    end=warmup+horizon
    area_q=0.;area_busy=0.;previous=0.;oldq=0;oldbusy=0
    events=[];customers=[];completions=0
    def monitor():
        nonlocal previous,oldq,oldbusy,area_q,area_busy
        now=env.now
        dt=max(0.,min(now,end)-max(previous,warmup))
        area_q+=oldq*dt;area_busy+=oldbusy*dt
        previous=now;oldq=len(resource.queue);oldbusy=resource.count
        if warmup<=now<=end:events.append({"time":now-warmup,"queue":oldq,"busy":oldbusy})
    def customer(number):
        nonlocal completions
        arrived=env.now
        monitor()
        with resource.request() as req:
            monitor()
            yield req
            monitor();started=env.now
            duration=float(rng.exponential(1/service))
            yield env.timeout(duration)
            monitor();finished=env.now
            if warmup<=finished<end:completions+=1
        monitor()
        if warmup<=arrived<end:
            customers.append({"id":number,"arrival":arrived-warmup,"start":started-warmup,
                              "end":finished-warmup,"wait":started-arrived,
                              "service":duration,"system":finished-arrived,
                              "finished_after_horizon":finished>end})
    def arrivals():
        number=0
        if arrival==0:return
        while True:
            gap=float(rng.choice(intervals)) if intervals is not None else float(rng.exponential(1/arrival))
            if gap<=0:raise ValueError("Resampled arrival intervals must be positive")
            if env.now+gap>=end:break
            yield env.timeout(gap)
            env.process(customer(number));number+=1
    env.process(arrivals());env.run(until=end);monitor()
    unfinished=sum(1 for p in resource.queue)+resource.count
    env.run() # drain arrival cohort, but monitor integration is clipped to end
    d=pd.DataFrame(customers)
    return {"mean_wait":float(d.wait.mean()) if len(d) else 0.,
            "mean_system":float(d.system.mean()) if len(d) else 0.,
            "Lq_time_average":area_q/horizon,"utilization":area_busy/(horizon*servers),
            "throughput_per_minute":completions/horizon,"cohort_size":len(d),
            "unfinished_at_horizon_all_arrivals":unfinished,"customers":d,
            "events":pd.DataFrame(events),"seed":seed}


def replicate(arrival,service,servers,replications=12,horizon=240.,warmup=60.,intervals=None):
    if not isinstance(replications,int) or replications<2:raise ValueError("Need integer >=2 replicates for uncertainty interval")
    if arrival*(horizon+warmup)*replications>500000:
        raise ValueError("Simulation budget exceeds 500,000 expected arrivals. Reduce demand, horizon or replications; analytic capacity remains a scenario calculation.")
    runs=[simulate(arrival,service,servers,seed=4032+i,horizon=horizon,warmup=warmup,intervals=intervals) for i in range(replications)]
    waits=np.array([r["mean_wait"] for r in runs])
    half=float(t.ppf(.975,replications-1)*waits.std(ddof=1)/np.sqrt(replications))
    return {"mean_wait":float(waits.mean()),"wait_ci95":[float(waits.mean()-half),float(waits.mean()+half)],
            "replicate_waits":waits.tolist(),"utilization":float(np.mean([r["utilization"] for r in runs])),
            "Lq_time_average":float(np.mean([r["Lq_time_average"] for r in runs])),
            "throughput_per_minute":float(np.mean([r["throughput_per_minute"] for r in runs])),
            "replications":replications,"horizon":horizon,"warmup":warmup,"first_run":runs[0]}
