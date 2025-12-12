import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
df = pd.read_csv('~/OGC/src/logs.csv')
# data['timestamp'] = pd.to_datetime(data['timestamp'])
# data.set_index('timestamp', inplace=True)
# data.sort_index(inplace=True)


def get_logs(data):
    """Returns the logs DataFrame."""

    eval_AsymmAdvantages6_9 = data['eval/a0:test_return:Overcooked-AsymmAdvantages6_9']
    reward = data["reward"]
    # total_loss = data.iloc[:, 1]
    return reward

eval_AsymmAdvantages6_9 = df['eval/a0:test_return:Overcooked-AsymmAdvantages6_9']

# nz=[]
# for i in range(df.shape[0]):
#     if eval_AsymmAdvantages6_9[i] != 0:
#         nz.append((eval_AsymmAdvantages6_9[i], i))

# print(get_logs(df.head(50)))
# print( "kire parsa koochike", df.columns[1])
# print(nz)
print(df['reward'])

print(df.iloc[:,19])


# plt.plot(df.iloc[:,0], df['reward'], label='Reward')
# plt.xlabel('steps')
# plt.ylabel('Reward')
# plt.title('Reward over Time')
# plt.show()

# xpoints = np.array([1, 8])
# ypoints = np.array([3, 10])

# plt.plot(xpoints, ypoints)
# plt.grid(True)
# plt.show()
