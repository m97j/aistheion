"""Privileged geometric contact feedback for a bounded competence diagnostic.

This controller reads evaluator pose/velocity, including during blackout.
It is not an admissible image policy or a learned world-model result.
"""
import heapq
import numpy as np

BOUNDARY = np.array([[-60.,0.],[60.,0.],[60.,30.],[15.,30.],
                     [15.,120.],[-15.,120.],[-15.,30.],[-60.,30.]])
BOXES = ((-78.,78.,-18.,48.),(-33.,33.,12.,138.))
WAYPOINTS = np.array([[-80.,-20.],[80.,-20.],[80.,50.],[35.,50.],
                      [35.,140.],[-35.,140.],[-35.,50.],[-80.,50.]])


def rotation(theta):
    return np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])


def cross(a,b):
    return float(a[0]*b[1]-a[1]*b[0])


def inside(point):
    x,y=point
    return any(lo<x<hi and bottom<y<top for lo,hi,bottom,top in BOXES)


def clear_segment(a,b):
    """Reject intersections with interiors of conservatively inflated rectangles."""
    a,b=np.asarray(a,float),np.asarray(b,float)
    for lo,hi,bottom,top in BOXES:
        low,high=0.,1.
        for axis,(left,right) in enumerate(((lo,hi),(bottom,top))):
            delta=b[axis]-a[axis]
            if abs(delta)<1e-12:
                if not left<a[axis]<right:
                    low,high=1.,0.
                    break
            else:
                t0,t1=sorted(((left-a[axis])/delta,(right-a[axis])/delta))
                low,high=max(low,t0),min(high,t1)
        if low<high-1e-12:
            return False
    return True


def route(start,goal):
    """Shortest path in a fixed conservative visibility graph; no simulator calls."""
    start,goal=np.asarray(start,float),np.asarray(goal,float)
    if inside(start) or inside(goal):
        return None
    nodes=np.vstack([start,goal,WAYPOINTS])
    distances=[float("inf")]*len(nodes)
    previous=[None]*len(nodes)
    distances[0]=0.
    queue=[(0.,0)]
    while queue:
        distance,i=heapq.heappop(queue)
        if distance!=distances[i]:
            continue
        if i==1:
            chain=[1]
            while previous[chain[-1]]!=0:
                chain.append(previous[chain[-1]])
            return nodes[chain[-1]].copy(),float(distance)
        for j in range(len(nodes)):
            if j==i or not clear_segment(nodes[i],nodes[j]):
                continue
            candidate=distance+float(np.linalg.norm(nodes[j]-nodes[i]))
            if candidate<distances[j]-1e-10:
                distances[j],previous[j]=candidate,i
                heapq.heappush(queue,(candidate,j))
    return None


def contacts():
    result=[]
    for index,(a,b) in enumerate(zip(BOUNDARY,np.roll(BOUNDARY,-1,axis=0))):
        tangent=(b-a)/np.linalg.norm(b-a)
        normal=np.array([-tangent[1],tangent[0]])
        for fraction in (.25,.5,.75):
            point=a+fraction*(b-a)
            result.append((index*3+int(fraction*4)-1,point,normal,tangent))
    return result


def cone_fit(point,normal,tangent,desired,friction):
    """Least-squares wrench projection onto one planar Coulomb contact cone."""
    lever=point-np.array([0.,45.])
    g=np.array([[*normal,cross(lever,normal)/45.],
                [*tangent,cross(lever,tangent)/45.]]).T
    candidates=[np.zeros(2)]
    if friction>0:
        free=np.linalg.lstsq(g,desired,rcond=None)[0]
        if free[0]>=0 and abs(free[1])<=friction*free[0]:
            candidates.append(free)
    for ratio in sorted(set((-friction,0.,friction))):
        ray=np.array([1.,ratio])
        column=g@ray
        magnitude=max(0.,float(column@desired)/float(column@column))
        candidates.append(ray*magnitude)
    errors=[float(np.sum((g@x-desired)**2)) for x in candidates]
    index=int(np.argmin(errors))
    return candidates[index],errors[index]


def velocity_command(proprio,desired_velocity):
    """Invert the nominal ten-substep PD velocity response, then bound commands."""
    p=np.asarray(proprio,float)
    v=np.asarray(desired_velocity,float)
    if p.shape!=(4,) or v.shape!=(2,) or not np.isfinite([*p,*v]).all():
        raise ValueError("finite agent proprioception and target velocity required")
    matrix=np.linalg.matrix_power(np.array([[.99,.008],[-1.,.8]]),10)
    displacement=(v-matrix[1,1]*p[2:])/(-matrix[1,0])
    return (np.clip(displacement,-40.,40.)/100.).astype(np.float32)


class ContactFeedback:
    def __init__(self,friction,*,access):
        if access!="evaluator_only" or friction not in (0.,1.):
            raise ValueError("explicit evaluator-only material condition required")
        self.friction,self.previous=friction,None

    def command(self,proprio,state,goal,tick,*,access):
        if access!="evaluator_only" or type(tick) is not int or not 0<=tick<24:
            raise ValueError("evaluator-only control tick required")
        p=np.asarray(proprio,float)
        origin=np.asarray(state["state7"][2:4],float)
        theta=float(state["block_angle_unwrapped"])
        velocity=np.asarray(state["block_velocity"],float)
        omega=float(state["block_angular_velocity"])
        goal=np.asarray(goal,float)
        if p.shape!=(4,) or goal.shape!=(7,) or not np.isfinite([*p,*origin,theta,*velocity,omega,*goal]).all():
            raise ValueError("finite native pose/velocity required")
        if tick<2:
            return np.zeros(2,np.float32),dict(mode="shared_prefix",tick=tick)
        r=rotation(theta)
        com=origin+r@np.array([0.,45.])
        target_com=goal[2:4]+rotation(goal[4])@np.array([0.,45.])
        remaining=max(.3,(24-tick)*.1)
        acceleration=2*(target_com-com-velocity*remaining)/remaining**2
        acceleration*=min(1.,200./max(1e-12,np.linalg.norm(acceleration)))
        angle_error=(goal[4]-theta+np.pi)%(2*np.pi)-np.pi
        alpha=float(np.clip(2*(angle_error-omega*remaining)/remaining**2,-4.,4.))
        desired=np.r_[r.T@acceleration,3000.*alpha/45.]
        agent=r.T@(p[:2]-origin)
        scored=[]
        for identity,point,normal,tangent in contacts():
            force,error=cone_fit(point,normal,tangent,desired,self.friction)
            stage=point-18.*normal
            if inside(stage):
                continue
            near=np.linalg.norm(agent-stage)<=12.
            path=(stage,float(np.linalg.norm(agent-stage))) if near else route(agent,stage)
            if path is None:
                continue
            waypoint,distance=path
            score=error/(float(desired@desired)+1.)+.15*(distance/80.)**2
            if self.previous is not None and identity!=self.previous:
                score+=.02
            scored.append((score,identity,point,normal,tangent,force,waypoint,near,distance))
        if not scored:
            # Retreat to the nearest exterior staging point; do not route through the body.
            candidates=[point-20.*normal for _,point,normal,_ in contacts()]
            candidates=[q for q in candidates if not inside(q)]
            waypoint=min(candidates,key=lambda q:float(np.linalg.norm(q-agent)))
            desired_velocity=velocity+r@((waypoint-agent)/.15)
            mode,identity,force,distance="retreat",None,np.zeros(2),float(np.linalg.norm(waypoint-agent))
        else:
            score,identity,point,normal,tangent,force,waypoint,near,distance=min(scored,key=lambda x:(x[0],x[1]))
            self.previous=identity
            lever=r@(point-np.array([0.,45.]))
            surface=velocity+omega*np.array([-lever[1],lever[0]])
            if near and force[0]>1e-6:
                # A short-horizon impulse approximation requests the selected cone direction.
                contact_force=r@(normal*force[0]+tangent*force[1])
                torque=cross(lever,contact_force)
                delta_velocity=.1*(contact_force+(torque/3000.)*np.array([-lever[1],lever[0]]))
                desired_velocity=surface+delta_velocity+r@((point-15.*normal-agent)/.15)
                mode="push"
            else:
                desired_velocity=surface+r@((waypoint-agent)/.15)
                mode="approach"
        speed=float(np.linalg.norm(desired_velocity))
        desired_velocity*=min(1.,140./max(speed,1e-12))
        command=velocity_command(p,desired_velocity)
        return command,dict(mode=mode,tick=tick,contact_id=identity,local_agent=agent.tolist(),
            waypoint_local=waypoint.tolist(),route_distance=distance,force_coefficients=force.tolist(),
            desired_wrench=desired.tolist(),desired_agent_velocity=desired_velocity.tolist(),
            remaining=remaining,privileged=True)
