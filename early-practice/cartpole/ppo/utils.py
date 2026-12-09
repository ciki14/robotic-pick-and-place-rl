import numpy as np
import os
import matplotlib.pyplot as plt
from matplotlib import ticker
os.environ['KMP_DUPLICATE_LIB_OK']='True'

def unwrapp_obs(obs):
    return 0.1 * np.concatenate([obs['observation'], obs['desired_goal']])

class Process_Recorder:
    def __init__(self):
        self.load_train_process()
        self.trained = False

    def append(self, total_reward, success):
        self.episodes.append(len(self.episodes))
        self.total_rewards.append(total_reward)
        self.successes.append(success)

    def check_process(self, threshold= 10000):
        return len(self.episodes) >= threshold
    
    def compute_success_rate(self, successes):
        window_success_rate = np.convolve(successes, np.ones(100)/100, mode='valid')
        success_99 = successes[:99]
        sum_first_n = np.array([np.sum(success_99[:n+1]) for n in range(len(success_99))])
        success_rate_99 = sum_first_n / (np.arange(len(success_99)) + 1)
        success_rate = np.concatenate((success_rate_99, window_success_rate))

        return success_rate

    def smooth(self, arr, window_size):
        arr = np.convolve(arr, np.ones(window_size)/window_size, mode='valid')

        return arr

    def eval(self, window_size= 50, y_min= -500, y_max= 500):
        smoothed_rewards = self.smooth(self.total_rewards, window_size= window_size)

        success_rate = self.compute_success_rate(self.successes)
        smoothed_success_rate = self.smooth(success_rate, window_size= window_size)

        fig, axs = plt.subplots(1, 2, figsize=(10, 5))
        fig.subplots_adjust(wspace=0.4)

        axs[0].plot(self.episodes, self.total_rewards)
        axs[0].plot(range(window_size - 1, len(self.total_rewards)), smoothed_rewards, c= 'r')
        axs[0].set_ylim(y_min, y_max)
        axs[0].set_xlabel('Episode')
        axs[0].set_ylabel('Total Reward')
        axs[0].set_title(f'Rewards \n smoothing window size: {window_size}')

        axs[1].plot(self.episodes, success_rate)
        axs[1].plot(range(window_size - 1, len(success_rate)), smoothed_success_rate, c= 'r')
        axs[1].yaxis.set_major_formatter(ticker.PercentFormatter(xmax=1, decimals=1))
        axs[1].set_ylim(0, 1)
        axs[1].set_xlabel('Episode')
        axs[1].set_ylabel('Success Rate in %')
        axs[1].set_title(f'Success Rate \n smoothing window size: {window_size}')
        
        if not os.path.exists('data'):
            os.makedirs('data')
        
        plt.tight_layout()
        plt.savefig('data/train_process.png')
        plt.show()
        
    def load_train_process(self):
        if os.path.exists('data/old_episodes.npy'):
            self.episodes = np.load('data/old_episodes.npy').tolist()
        else:
            self.episodes = []

        if os.path.exists('data/old_total_rewards.npy'):    
            self.total_rewards = np.load('data/old_total_rewards.npy').tolist()
        else:
            self.total_rewards = []

        if os.path.exists('data/old_successes.npy'):
            self.successes = np.load('data/old_successes.npy').tolist()
        else:
            self.successes = []

    def save_train_process(self):
        if not os.path.exists('data'):
            os.makedirs('data')
        np.save('data/old_episodes.npy', self.episodes)
        np.save('data/old_total_rewards.npy', self.total_rewards)
        np.save('data/old_successes.npy', self.successes)

    def __len__(self):
        return len(self.episodes)