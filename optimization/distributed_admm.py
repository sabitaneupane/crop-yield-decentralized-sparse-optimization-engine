"""
optimization/distributed_admm.py - train across many nodes WITHOUT sharing data (Week 7).

Each node (here: one region, North / South / East / West) keeps its own rows.
Together they solve

    minimize   (1/N) * sum_i  MSE_i(theta)   +   lam * sum(|W|)
               (each node's loss on its own rows)   (L1: sparse weights)

with CONSENSUS ADMM. Every node has its own copy theta_i, and they must
agree on one shared model z  (theta_i = z). One round:

  1. node update  (on every node, in parallel, with its own data only)
        theta_i = argmin  MSE_i(theta) + rho/2 * ||theta - z + u_i||^2
        (solved roughly, with local_steps gradient steps)
  2. z update     (on the coordinator, sees only the vectors theta_i + u_i)
        z = soft_threshold( mean_i(theta_i + u_i),  lam / rho )   on the weights
        z = mean_i(theta_i + u_i)                                on the biases
        -> this is the Week 6 L1 proximal step, now applied to the shared model
  3. dual update  (on every node)
        u_i = u_i + theta_i - z
        u_i adds up how far node i is from the shared model, and pulls it back.

What leaves a node: theta_i, u_i (3,457 numbers each) and one loss number.
The rows X, y never leave the node.

Stopping signals (Boyd et al. 2011):
    primal residual  r = sqrt( sum_i ||theta_i - z||^2 )   do the nodes agree?
    dual residual    s = rho * sqrt(N) * ||z - z_previous||  has z stopped moving?

Backends: how the nodes run
    "serial"  - one after the other (reference)
    "thread"  - one thread per node (multi-threading)
    "process" - one process per node (multiprocessing; the data is sent to
                the process once at the start and stays there)
"""

import time
import multiprocessing
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from optimization.proximal import soft_threshold
from models import neural_network, linear_model

MODELS = {"mlp": neural_network, "linear": linear_model}


class Node:
    """One node: its own data, its own copy theta_i and its own dual vector u_i."""

    def __init__(self, name, X, y, model, theta_start, rho, step_size, local_steps):
        self.name = name
        self.X = X
        self.y = y
        self.model = model                 # "mlp" or "linear" (a name, so it can be sent to a process)
        self.theta = theta_start.copy()
        self.u = np.zeros(len(theta_start))
        self.rho = rho
        self.step_size = step_size
        self.local_steps = local_steps

    def loss(self, theta):
        return MODELS[self.model].loss_mse(theta, self.X, self.y)

    def step(self, z, first_round):
        """
        One ADMM round on this node.
        Gets the shared model z. Returns (theta_i, u_i, loss of z on my rows, compute seconds).
        """
        start_time = time.perf_counter()
        gradient_mse = MODELS[self.model].gradient_mse

        # 3. dual update for the previous round (now that the new z is known)
        if not first_round:
            self.u = self.u + self.theta - z

        loss_at_z = self.loss(z)

        # 1. node update: a few gradient steps on  MSE_i(theta) + rho/2 ||theta - z + u_i||^2
        theta = self.theta
        for k in range(self.local_steps):
            gradient = gradient_mse(theta, self.X, self.y) + self.rho * (theta - z + self.u)
            theta = theta - self.step_size * gradient
        self.theta = theta

        return self.theta, self.u, loss_at_z, time.perf_counter() - start_time


def _process_worker(node, connection):
    """Runs inside a separate process: wait for z, do one round, send the answer back."""
    while True:
        message = connection.recv()
        if message is None:
            break
        z, first_round = message
        connection.send(node.step(z, first_round))
    connection.close()


class _Cluster:
    """Runs one round on all nodes with the chosen backend."""

    def __init__(self, nodes, backend):
        self.nodes = nodes
        self.backend = backend
        if backend == "thread":
            self.pool = ThreadPoolExecutor(max_workers=len(nodes))
        elif backend == "process":
            context = multiprocessing.get_context("spawn")      # same on macOS, Linux, Windows, Colab
            self.connections = []
            self.processes = []
            for node in nodes:
                parent_end, child_end = context.Pipe()
                process = context.Process(target=_process_worker, args=(node, child_end), daemon=True)
                process.start()
                self.connections.append(parent_end)
                self.processes.append(process)
        elif backend != "serial":
            raise ValueError("backend must be 'serial', 'thread' or 'process'")

    def round(self, z, first_round):
        if self.backend == "serial":
            return [node.step(z, first_round) for node in self.nodes]
        if self.backend == "thread":
            return list(self.pool.map(lambda node: node.step(z, first_round), self.nodes))
        for connection in self.connections:
            connection.send((z, first_round))
        return [connection.recv() for connection in self.connections]

    def close(self):
        if self.backend == "thread":
            self.pool.shutdown()
        elif self.backend == "process":
            for connection in self.connections:
                connection.send(None)
            for process in self.processes:
                process.join()


def consensus_admm(node_data, theta_start, lam, mask, model="mlp", rho=1.0, step_size=0.02,
                   local_steps=10, rounds=100, backend="thread", tolerance=0.0):
    """
    Decentralized sparse training with consensus ADMM.

    node_data   - {"North": (X, y), ...}: the rows of each node (they stay on the node)
    theta_start - starting parameters (all nodes and z start here)
    lam         - L1 strength (lam = 0: no sparsity)
    mask        - True for parameters that get the L1 shrinkage (the weights)
    model       - "mlp" (the crop-yield network) or "linear" (convex check)
    rho         - ADMM penalty: how strongly the nodes are pulled to agree
    step_size, local_steps - the gradient steps each node does per round
    rounds      - number of ADMM rounds
    backend     - "serial", "thread" or "process"
    tolerance   - stop early when both residuals are below it (0 = run all rounds)

    Returns:
        z       - the shared (consensus) model
        history - dict of lists, one value per round:
                  loss (training MSE of z, mean over nodes), objective (loss + L1 term),
                  primal_residual, dual_residual, nonzeros, round_time, compute_time
    """
    nodes = [Node(name, X, y, model, theta_start, rho, step_size, local_steps)
             for name, (X, y) in node_data.items()]
    n_nodes = len(nodes)
    cluster = _Cluster(nodes, backend)

    z = theta_start.copy()
    history = {"loss": [], "objective": [], "primal_residual": [], "dual_residual": [],
               "nonzeros": [], "round_time": [], "compute_time": []}
    try:
        for round_number in range(rounds):
            start_time = time.perf_counter()
            answers = cluster.round(z, first_round=(round_number == 0))
            thetas = np.array([answer[0] for answer in answers])
            us = np.array([answer[1] for answer in answers])
            loss_at_z = np.mean([answer[2] for answer in answers])

            # 2. z update: average, then the L1 proximal step on the weights
            z_previous = z
            z = np.mean(thetas + us, axis=0)
            z[mask] = soft_threshold(z[mask], lam / rho)

            history["round_time"].append(time.perf_counter() - start_time)
            history["compute_time"].append(max(answer[3] for answer in answers))
            history["loss"].append(loss_at_z)                    # loss of the z this round started from
            history["objective"].append(loss_at_z + lam * np.sum(np.abs(z_previous[mask])))
            history["primal_residual"].append(np.sqrt(np.sum((thetas - z) ** 2)))
            history["dual_residual"].append(rho * np.sqrt(n_nodes) * np.linalg.norm(z - z_previous))
            history["nonzeros"].append(int(np.sum(z[mask] != 0)))

            if (tolerance > 0 and history["primal_residual"][-1] < tolerance
                    and history["dual_residual"][-1] < tolerance):
                break
    finally:
        cluster.close()

    return z, history
