import logging
import os
import sys

import gurobipy as gp
import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "src")))

from pytelo.wstl.wstl import to_ast  # NOQA
from pytelo.wstl.wstl2milp import wstl2milp  # NOQA

logger = logging.getLogger(__name__)


def get_w_dict(A, B, C, U, Bound):
    w_dict = {}
    w_dict["visitAx"] = [f"(x>={A[0,0]})and(x<={A[0,1]})".replace(".", "_"), "w1"]
    w_dict["visitAy"] = [f"(y>={A[1,0]})and(y<={A[1,1]})".replace(".", "_"), "w2"]

    w_dict["visitBx"] = [f"(x>={B[0,0]})and(x<={B[0,1]})".replace(".", "_"), "w3"]
    w_dict["visitBy"] = [f"(y>={B[1,0]})and(y<={B[1,1]})".replace(".", "_"), "w4"]

    w_dict["visitCx"] = [f"(x>={C[0,0]}_)and(x<={C[0,1]}_)".replace(".", "_"), "w5"]
    w_dict["visitCy"] = [f"(y>={C[1,0]}_)and(y<={C[1,1]}_)".replace(".", "_"), "w6"]

    w_dict["unsafeX"] = [f"(x<={U[0,0]}_)or(x>={U[0,1]})".replace(".", "_"), "w7"]
    w_dict["unsafeY"] = [f"(y<={U[1,0]}_)or(y>={U[1,1]})".replace(".", "_"), "w8"]

    w_dict["inBoundx"] = [f"(x>={Bound[0,0]})and(x<={Bound[0,1]})".replace(".", "_"), "w9"]
    w_dict["inBoundy"] = [f"(y>={Bound[1,0]})and(y<={Bound[1,1]})".replace(".", "_"), "w10"]

    w_dict["visitA"] = [f"({w_dict['visitAx'][0]})and({w_dict['visitAy'][0]})", "w11"]
    w_dict["visitB"] = [f"({w_dict['visitBx'][0]})and({w_dict['visitBy'][0]})", "w12"]
    w_dict["visitAorB"] = [f"({w_dict['visitA'][0]})or({w_dict['visitB'][0]})", "w13"]
    w_dict["FvisitAorB"] = [f"F[0,10]({w_dict['visitAorB'][0]})", "w14"]

    w_dict["visitC"] = [f"({w_dict['visitCx'][0]})and({w_dict['visitCy'][0]})", "w15"]
    w_dict["GvisitC"] = [f"G[0,10]({w_dict['visitC'][0]})", "w16"]
    w_dict["FGvisitC"] = [f"F[10,20]({w_dict['GvisitC'][0]})", "w17"]

    w_dict["safe"] = [f"({w_dict['unsafeX'][0]})or({w_dict['unsafeY'][0]})", "w18"]
    w_dict["Gsafe"] = [f"G[0,20]({w_dict['safe'][0]})", "w19"]

    w_dict["inBound"] = [f"({w_dict['inBoundx'][0]})and({w_dict['inBoundy'][0]})", "w20"]
    w_dict["GinBound"] = [f"G[0,20]({w_dict['inBound'][0]})", "w21"]

    w_dict["visit"] = [f"({w_dict['FvisitAorB'][0]})and({w_dict['FGvisitC'][0]})", "w22"]
    w_dict["bounds"] = [f"({w_dict['GinBound'][0]})and({w_dict['Gsafe'][0]})", "w23"]

    w_dict["task"] = [f"({w_dict['visit'][0]})and({w_dict['bounds'][0]})", "w24"]

    return w_dict


def set_pytelo_weights(w_dict, weights):
    def make_weight_function(key):
        if len(weights[w_dict[key][0]]) > 2:
            w_func = np.concatenate((weights[w_dict[key][0]], weights[w_dict[key][0]]))
        else:
            w_func = weights[w_dict[key][0]]

        return lambda i: w_func[i]

    pytelo_weights = {}
    for key in w_dict.keys():
        pytelo_weights[w_dict[key][1]] = make_weight_function(key)
    return pytelo_weights


def generate_weights(w_dict, bounds=[0.01, 1]):
    wf1 = bounds[0] + (bounds[1] - bounds[0]) * np.random.rand(21)
    wf2 = bounds[0] + (bounds[1] - bounds[0]) * np.random.rand(21)
    wg1 = bounds[0] + (bounds[1] - bounds[0]) * np.random.rand(21)
    wg2 = bounds[0] + (bounds[1] - bounds[0]) * np.random.rand(21)
    wg3 = bounds[0] + (bounds[1] - bounds[0]) * np.random.rand(21)

    wa = np.zeros((18, 2))
    for i in range(18):
        wa[i, :] = bounds[0] + (bounds[1] - bounds[0]) * np.random.rand(2)

    wo1 = bounds[0] + (bounds[1] - bounds[0]) * np.random.rand(2)

    weights = {
        w_dict["visitAx"][1]: lambda i: wa[0, i],
        w_dict["visitAy"][1]: lambda i: wa[1, i],
        w_dict["visitBx"][1]: lambda i: wa[2, i],
        w_dict["visitBy"][1]: lambda i: wa[3, i],
        w_dict["visitCx"][1]: lambda i: wa[4, i],
        w_dict["visitCy"][1]: lambda i: wa[5, i],
        w_dict["unsafeX"][1]: lambda i: wa[6, i],
        w_dict["unsafeY"][1]: lambda i: wa[7, i],
        w_dict["inBoundx"][1]: lambda i: wa[8, i],
        w_dict["inBoundy"][1]: lambda i: wa[9, i],
        w_dict["visitA"][1]: lambda i: wa[10, i],
        w_dict["visitB"][1]: lambda i: wa[11, i],
        w_dict["visitAorB"][1]: lambda i: wo1[i],
        w_dict["FvisitAorB"][1]: lambda i: wf1[i],
        w_dict["visitC"][1]: lambda i: wa[12, i],
        w_dict["GvisitC"][1]: lambda i: wg1[i],
        w_dict["FGvisitC"][1]: lambda i: wf2[i],
        w_dict["safe"][1]: lambda i: wa[13, i],
        w_dict["Gsafe"][1]: lambda i: wg2[i],
        w_dict["inBound"][1]: lambda i: wa[14, i],
        w_dict["GinBound"][1]: lambda i: wg3[i],
        w_dict["visit"][1]: lambda i: wa[15, i],
        w_dict["bounds"][1]: lambda i: wa[16, i],
        w_dict["task"][1]: lambda i: wa[17, i],
    }

    return weights


def get_trajectory(model, horizon):
    logger.info("Extracting trajectory from model...")
    trajectory = np.zeros((horizon, 2))

    try:
        for i in range(horizon):
            trajectory[i, 0] = model.getVarByName("x_" + str(i)).x
            trajectory[i, 1] = model.getVarByName("y_" + str(i)).x

        return trajectory
    except Exception as e:
        logger.error(f"Failed to extract trajectory: {e}")
        return None


def add_dynamic_constraints(wstl, q_0, horizon, control_bounds, state_bounds):
    x = dict()
    y = dict()
    vx = dict()
    ax = dict()
    vy = dict()
    ay = dict()

    for t in range(horizon):
        x[t] = wstl.model.addVar(lb=state_bounds[0, 0], ub=state_bounds[0, 1], name=f"x_{t}")
        y[t] = wstl.model.addVar(lb=state_bounds[1, 0], ub=state_bounds[1, 1], name=f"y_{t}")
        vx[t] = wstl.model.addVar(lb=-2, ub=2, name=f"vx_{t}")
        vy[t] = wstl.model.addVar(lb=-2, ub=2, name=f"vy_{t}")
        ax[t] = wstl.model.addVar(lb=control_bounds["lb"], ub=control_bounds["ub"], name=f"ax_{t}")
        ay[t] = wstl.model.addVar(lb=control_bounds["lb"], ub=control_bounds["ub"], name=f"ay_{t}")

    wstl.variables["x"] = x
    wstl.variables["y"] = y
    wstl.variables["vx"] = vx
    wstl.variables["vy"] = vy
    wstl.variables["ax"] = ax
    wstl.variables["ay"] = ay

    wstl.model.addConstr(x[0] == q_0["x"], name="init_x")
    wstl.model.addConstr(y[0] == q_0["y"], name="init_y")
    wstl.model.addConstr(vx[0] == 0, name="init_vx")
    wstl.model.addConstr(vy[0] == 0, name="init_vy")
    wstl.model.addConstr(ax[0] == 0, name="init_ax")
    wstl.model.addConstr(ay[0] == 0, name="init_ay")

    for t in range(horizon - 1):
        wstl.model.addConstr(x[t + 1] == x[t] + vx[t], name=f"dyn_x_{t}")
        wstl.model.addConstr(y[t + 1] == y[t] + vy[t], name=f"dyn_y_{t}")
        wstl.model.addConstr(vx[t + 1] == vx[t] + ax[t], name=f"dyn_v_{t}")
        wstl.model.addConstr(vy[t + 1] == vy[t] + ay[t], name=f"dyn_w_{t}")
    return wstl


def synthesize_trajectory(weights):
    initial_state = [1, 1]  # [x, y, theta]

    A = np.array([[7, 9], [1, 3]])
    B = np.array([[1, 3], [7, 9]])
    C = np.array([[7, 9], [7, 9]])
    U = np.array([[3, 6], [3, 6]])
    Bound = np.array([[0, 10], [0, 10]])

    w = get_w_dict(A, B, C, U, Bound)

    visitAx = f"&&^{w['visitAx'][1]}(x>{A[0,0]}, x<{A[0,1]})"
    visitAy = f"&&^{w['visitAy'][1]}(y>{A[1,0]}, y<{A[1,1]})"
    visitA = f"&&^{w['visitA'][1]}( {visitAx}, {visitAy} )"

    visitBx = f"&&^{w['visitBx'][1]}(x>{B[0,0]}, x<{B[0,1]})"
    visitBy = f"&&^{w['visitBy'][1]}(y>{B[1,0]}, y<{B[1,1]})"
    visitB = f"&&^{w['visitB'][1]}( {visitBx}, {visitBy} )"

    visitAorB = f"||^{w['visitAorB'][1]} ( {visitA}, {visitB} )"
    FvisitAorB = f"F[0,10]^{w['FvisitAorB'][1]} ( {visitAorB} )"

    visitCx = f"&&^{w['visitCx'][1]}(x>{C[0,0]}, x<{C[0,1]})"
    visitCy = f"&&^{w['visitCy'][1]}(y>{C[1,0]}, y<{C[1,1]})"
    visitC = f"&&^{w['visitC'][1]}( {visitCx}, {visitCy} )"
    FGvisitC = f"F[10,20]^{w['FGvisitC'][1]} G[0,10]^{w['GvisitC'][1]}( {visitC} )"

    inBoundx = f"&&^{w['inBoundx'][1]}(x>{Bound[0,0]}, x<{Bound[0,1]})"
    inBoundy = f"&&^{w['inBoundy'][1]}(y>{Bound[1,0]}, y<{Bound[1,1]})"
    inBound = f"&&^{w['inBound'][1]} ( {inBoundx}, {inBoundy} )"
    GinBound = f"G[0,20]^{w['GinBound'][1]}( {inBound} )"

    unsafeX = f"||^{w['unsafeX'][1]}(x<{U[0,0]}, x>{U[0,1]})"
    unsafeY = f"||^{w['unsafeY'][1]}(y<{U[1,0]}, y>{U[1,1]})"
    safe = f"||^{w['safe'][1]}( {unsafeX}, {unsafeY} )"
    Gsafe = f"(G[0,20]^{w['Gsafe'][1]} ({safe}))"

    visit = f"&&^{w['visit'][1]}( {FvisitAorB}, {FGvisitC} )"
    bounds = f"&&^{w['bounds'][1]}( {GinBound}, {Gsafe} )"

    task = f"&&^{w['task'][1]}( {visit}, {bounds} )"

    control_bounds = {"lb": -1, "ub": 1}
    q_0 = {"x": initial_state[0], "y": initial_state[1]}

    pytelo_weights = set_pytelo_weights(w, weights)

    ast = to_ast(task, pytelo_weights)
    wstl_milp = wstl2milp(ast)

    wstl_milp.model.setParam("MIPFocus", 2)
    wstl_milp.model.setParam("TimeLimit", 600)

    wstl_milp = add_dynamic_constraints(
        wstl=wstl_milp, q_0=q_0, horizon=21, control_bounds=control_bounds, state_bounds=Bound
    )

    z_formula, rho_formula = wstl_milp.translate(satisfaction=True)

    wstl_milp.model.addConstr(rho_formula >= 1, name="spec_satisfaction")

    input_objective = gp.quicksum(
        wstl_milp.variables["ax"][t] ** 2 + wstl_milp.variables["ay"][t] ** 2 for t in range(21)
    )
    wstl_milp.model.setObjective(rho_formula - 2 * input_objective, gp.GRB.MAXIMIZE)
    wstl_milp.model.update()

    wstl_milp.model.optimize()

    trajectory = get_trajectory(wstl_milp.model, horizon=21)

    return trajectory


def w_map(weights, w_dict):
    w_map = {}
    for key in w_dict.keys():
        if key.startswith("F") or key.startswith("G"):
            if key == w_dict["FGvisitC"]:
                w_map[w_dict[key][0]] = np.array(
                    [weights[f"{w_dict[key][1]}"](i) for i in range(10, 21)]
                )
                # w_map[w_dict[key][0]] = np.array([weights[f'{w_dict[key][1]}'](i) for i in range(11)])
            elif key == w_dict["GvisitC"]:
                w_map[w_dict[key][0]] = np.array(
                    [weights[f"{w_dict[key][1]}"](i) for i in range(11)]
                )
            elif key == w_dict["FvisitAorB"]:
                w_map[w_dict[key][0]] = np.array(
                    [weights[f"{w_dict[key][1]}"](i) for i in range(11)]
                )
            else:
                w_map[w_dict[key][0]] = np.array(
                    [weights[f"{w_dict[key][1]}"](i) for i in range(21)]
                )
        else:
            w_map[w_dict[key][0]] = np.array([weights[f"{w_dict[key][1]}"](i) for i in range(2)])
    return w_map
