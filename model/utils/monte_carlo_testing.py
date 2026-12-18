from dsp_transport.calculate_transport import transport
import numpy as np
import matplotlib.pyplot as plt


qs_vals = []
slopes = []
discharge = []

qvals = np.arange(0, 10, 0.5)
for q in qvals:
    iters = 20
    for i in range(iters):
        fractions = {1: 0,
                    0: 0,
                    -1: 0.0004,
                    -2: 0.0009,
                    -2.5: 0.0034,
                    -3: 0.0104,
                    -3.5: 0.0202,
                    -4: 0.0403,
                    -4.5: 0.077,
                    -5: 0.1305,
                    -5.5: 0.1775,
                    -6: 0.2064,
                    -6.5: 0.1765,
                    -7: 0.1032,
                    -7.5: 0.0423,
                    -8: 0.01,
                    -8.5: 0.0009,
                    -9: 0.0001}
        slope_in = 0.02
        if i == 0:
            slope = slope_in
        else:
            slope = np.random.normal(slope_in, 0.05*slope_in)
        slopes.append(slope)
        q_in = q
        # depth = np.random.normal(0.35, 0.05)
        depth = 0.2 * q**0.55
        # width = np.random.normal(7, 1)
        width = 5 * q**0.2
        q_interval = 900

        qs = transport(fractions, slope, q_in, depth, width, q_interval)
        qs_vals.append(sum(val[1] for key, val in qs.items()))
        discharge.append(q_in)

fig, ax = plt.subplots()
ax.scatter(discharge, qs_vals)
ax.set_xlabel('Discharge')
ax.set_ylabel('Qs Values')
ax.set_xscale('log')
ax.set_yscale('log')
plt.show()

# print(np.mean(qs_vals))
# print(np.min(qs_vals))
# print(np.max(qs_vals))
print('done')