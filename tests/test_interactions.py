"""Real-data UI controls execute while ALL outbound socket connections are forbidden."""
import json
import socket
import pytest
from streamlit.testing.v1 import AppTest
from src.config import ROOT


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def blocked(*args,**kwargs):raise AssertionError("Unexpected outbound network during offline demo")
    monkeypatch.setattr(socket.socket,"connect",blocked)
    monkeypatch.setattr(socket,"create_connection",blocked)


def open_page(name):
    a=AppTest.from_file(str(ROOT/"app.py"),default_timeout=60).run()
    a.switch_page(f"pages/{name}").run()
    assert not a.exception
    return a


def widget(items,label):return next(w for w in items if w.label==label)


def test_f1_selectors_replay_and_teaching_controls():
    a=open_page("01_F1_Tyre_Intelligence.py")
    widget(a.selectbox,"Race").set_value("Spanish").run()
    assert not a.exception
    widget(a.selectbox,"Driver").set_value("NOR").run()
    stints=widget(a.selectbox,"Tyre stint").options
    if len(stints)>1:widget(a.selectbox,"Tyre stint").select_index(1).run()
    replay=widget(a.slider,"Replay through race lap")
    old=next(m.value for m in a.metric if m.label=="Latest pace loss")
    replay.set_value(replay.min).run()
    assert not a.exception
    new=next(m.value for m in a.metric if m.label=="Latest pace loss")
    assert new!=old
    assert len(a.get("plotly_chart"))>=7


def test_queue_form_changes_analysis_and_empirical_arrival_mode():
    a=open_page("02_Airport_Queue_Lab.py")
    old=a.metric[0].value
    widget(a.slider,"Demand multiplier").set_value(.5)
    widget(a.slider,"Parallel resources").set_value(4)
    widget(a.number_input,"ASSUMED service rate / resource / minute").set_value(5.)
    widget(a.number_input,"ASSUMED seconds per native arrival unit").set_value(2.)
    widget(a.number_input,"Target mean wait (minutes)").set_value(.5)
    widget(a.slider,"Replications").set_value(4)
    widget(a.slider,"Observation horizon (minutes)").set_value(60)
    widget(a.selectbox,"Arrival simulation mode").set_value("Resampled observed arrival shape")
    widget(a.button,"Run capacity scenario").click().run()
    assert not a.exception and a.metric[0].value!=old
    assert "4.59" in a.metric[0].value


def test_smog_horizon_kernel_and_teaching():
    a=open_page("03_Lahore_Smog.py")
    old=json.loads(a.get("plotly_chart")[0].proto.spec)
    widget(a.slider,"Exploration forecast horizon (days)").set_value(3)
    widget(a.selectbox,"Forecast kernel").set_value("RBF")
    widget(a.button,"Run GP forecast").click().run()
    assert not a.exception
    new=json.loads(a.get("plotly_chart")[0].proto.spec)
    assert len(new["data"][0]["x"])==3 and len(old["data"][0]["x"])==7
    widget(a.slider,"Teaching kernel length scale").set_value(2.).run()
    assert not a.exception


def test_kepler_window_kernel_mask_and_view():
    a=open_page("04_Kepler_Transit_Lab.py")
    old=a.metric[1].value
    widget(a.selectbox,"Cached analysis window (BKJD)").set_value("515–535")
    widget(a.selectbox,"Stellar baseline kernel").set_value("RBF")
    widget(a.slider,"Transit mask width × known duration").set_value(2.)
    widget(a.button,"Analyze known transit").click().run()
    assert not a.exception and a.metric[1].value!=old
    widget(a.radio,"Light-curve view").set_value("Phase folded").run()
    assert not a.exception
    plot=json.loads(a.get("plotly_chart")[0].proto.spec)
    assert "Phase offset" in plot["layout"]["xaxis"]["title"]["text"]

pytestmark = pytest.mark.data
