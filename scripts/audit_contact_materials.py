"""Inspect source-bound isolated shape constructors without advancing physics."""
from pathlib import Path
import argparse,ast,hashlib,json
import pymunk
import pygame


def audit(source):
    text=source.read_text(encoding="utf-8");tree=ast.parse(text)
    methods=[n for cls in tree.body if isinstance(cls,ast.ClassDef) for n in cls.body
             if isinstance(n,ast.FunctionDef) and n.name in ("add_circle","add_tee","_add_segment")]
    if len(methods)!=3:raise ValueError("expected exactly three native shape constructors")
    # No environment import, reset or setup. Execute just the pinned constructor AST.
    module=ast.Module(body=methods,type_ignores=[]);ast.fix_missing_locations(module)
    namespace={"pymunk":pymunk,"pygame":pygame}
    exec(compile(module,str(source),"exec"),namespace)
    class Holder:pass
    holder=Holder();holder.space=pymunk.Space()
    calls=0
    original_step=pymunk.Space.step
    def forbidden(*args,**kwargs):
        nonlocal calls
        calls+=1
        raise RuntimeError("physics advancement forbidden in offline material audit")
    pymunk.Space.step=forbidden
    try:
        circle=namespace["add_circle"](holder,(200,160),scale=40)
        tee=namespace["add_tee"](holder,(200,200),0)
        wall=namespace["_add_segment"](holder,(5,5),(506,5),2)
        before=dict(circle_body_friction=circle.friction,tee_body_friction=tee.friction,
            circle_shape_friction=sorted(s.friction for s in circle.shapes),
            tee_shape_friction=sorted(s.friction for s in tee.shapes),
            wall_shape_friction=wall.friction,
            circle_shape_elasticity=sorted(s.elasticity for s in circle.shapes),
            tee_shape_elasticity=sorted(s.elasticity for s in tee.shapes),
            circle_is_kinematic=circle.body_type==pymunk.Body.KINEMATIC,
            tee_is_dynamic=tee.body_type==pymunk.Body.DYNAMIC,
            tee_mass=tee.mass,tee_moment=tee.moment,tee_cog=list(tee.center_of_gravity))
        # Isolated setter-semantics checks: no environment or historical result mutation.
        circle.friction=.25;tee.friction=.25
        after_body=dict(circle=sorted(s.friction for s in circle.shapes),
                        tee=sorted(s.friction for s in tee.shapes))
        for s in (*circle.shapes,*tee.shapes):s.friction=1.
        after_shape=dict(circle=sorted(s.friction for s in circle.shapes),
                         tee=sorted(s.friction for s in tee.shapes),
                         circle_body_attribute=circle.friction,tee_body_attribute=tee.friction)
        return dict(schema="aistheion.material-constructor-audit.v1",
            source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
            pymunk_version=pymunk.version,constructors=[n.name for n in methods],
            source_constructed=before,after_body_attribute_change=after_body,
            after_explicit_shape_setter=after_shape,space_step_calls=calls,
            environment_resets=0,environment_instances=0,
            historical_collision_telemetry=False)
    finally:pymunk.Space.step=original_step


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    args=p.parse_args();result=audit(args.source)
    with args.output.open("x",encoding="utf-8") as f:json.dump(result,f,indent=2,allow_nan=False);f.write("\n")
    print(json.dumps(result))
