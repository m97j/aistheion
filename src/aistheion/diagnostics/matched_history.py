"""Evaluator-only construction of fixed matched-last-visible engineering pairs."""
import numpy as np


def rotation(theta):
    return np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])


def matched_cases():
    cases=[]
    # Fractional anchors avoid deliberate placement on integer raster boundaries.
    for anchor,(x,y,theta) in enumerate(((246.375,208.625,.35),(281.375,231.625,1.15))):
        origin=np.array([x,y]);com=origin+rotation(theta)@np.array([0.,45.])
        for kind in ("translation","rotation"):
            family=f"matched-history-74-engineering-a{anchor}-{kind}"
            for sign in (-1,1):
                velocity=np.array([40.*sign,0.]) if kind=="translation" else np.zeros(2)
                omega=.4*sign if kind=="rotation" else 0.
                initial_angle=theta-.2*omega
                initial_origin=com-.2*velocity-rotation(initial_angle)@np.array([0.,45.])
                cases.append(dict(case_id=family+("-minus" if sign<0 else "-plus"),family_id=family,
                    role="engineering",anchor=anchor,kind=kind,sign=sign,name=kind+str(sign),
                    seed=740100+anchor,state=[60.,60.,*initial_origin.tolist(),initial_angle,0.,0.],
                    goal_state=[20.,20.,350.,200.,theta,0.,0.],damping=1.,
                    block_velocity=velocity.tolist(),block_angular_velocity=omega,
                    matched_origin=origin.tolist(),matched_com=com.tolist(),matched_angle=theta))
    return cases


def validate_contract(c):
    expected=dict(unit="T74",horizon=12,resolution=96,blackout=[3,7],capture_ticks=[0,2],
                  forecast_ticks=[3,4,5,6],cases=matched_cases(),
                  estimators=["first_static","last_static","two_frame","swapped_history"],
                  match_position_tolerance=1e-9,match_angle_tolerance=1e-9,
                  require_exact_pixels=True,
                  budget=dict(native_attempts=450,phase_seconds=300,complete_runs=2,
                              full_resets=32,gpu_hours=0,training_updates=0),
                  scientific_admission=False,controller_evaluation=False)
    for key,value in expected.items():
        if c.get(key)!=value:raise ValueError("matched history contract changed: "+key)
    return c
