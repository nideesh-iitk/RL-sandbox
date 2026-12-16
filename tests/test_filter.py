import unittest
import numpy as np
from rlsandbox.agent import DQN
from rlsandbox.tasks import get_task,allowed_actions

class ActionFilterTests(unittest.TestCase):
    def test_beacon_filter_exact(self):
        task=get_task("beacon")
        env=task.make(14,"hard")
        obs=env.observe()
        m=allowed_actions(task,obs)
        self.assertEqual(m.shape,(4,)); self.assertTrue(m.any())
        for a in range(4):
            self.assertEqual(m[a],not bool(obs[2+a*3] or obs[3+a*3]))
        np.testing.assert_array_equal(allowed_actions(task,np.stack([obs,obs])),np.stack([m,m]))
    def test_orbital_mask(self):
        task=get_task("orbital")
        env=task.make(42,"hard"); env.pos=3; env.items=[(2,env.height-1,-1)]
        np.testing.assert_array_equal(allowed_actions(task,env.observe()),[False,True,True])
    def test_model_respects_filter(self):
        a=DQN(5,3,capacity=16)
        obs=np.zeros(5,np.float32)
        for _ in range(10): self.assertEqual(a.act(obs,1.,[False,True,False]),1)
        for _ in range(10): a.remember(obs,1,1,obs,False)
        self.assertTrue(np.isfinite(a.learn(batch=8,mask_fn=lambda x:np.tile([False,True,False],(len(x),1)))))

    def test_training_only_path_potential(self):
        from rlsandbox.tasks import path_potential
        task=get_task("beacon")
        env=task.make(55,"hard")
        p=path_potential(task,env)
        self.assertEqual(p(env.observe()),-env.distance(env.pos))
        env.pos=env.goal
        self.assertEqual(p(env.observe()),0)

    def test_rotation_action_consistency(self):
        from rlsandbox.tasks import rotate_beacon_batch
        for key in ("beacon","beacon-memory"):
            task=get_task(key); e=task.make(22,"normal")
            x=e.observe()[None,:]
            y=rotate_beacon_batch(task,x,1)
            np.testing.assert_array_equal(rotate_beacon_batch(task,y,3),x)
            np.testing.assert_array_equal(allowed_actions(task,y),np.roll(allowed_actions(task,x),-1,axis=1))
            self.assertEqual(y[0,0],-x[0,1]);self.assertEqual(y[0,1],x[0,0])
