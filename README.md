# lunar-lander-rl

Deep learning lab (AI25): training a reinforcement learning agent to play Lunar Lander with PyTorch and Gymnasium.

## What to look at

| File | What it is |
|---|---|
| `lunar_lander.ipynb` | The whole lab: the game, the random baseline, the network, the training and my experiments. Open this first. |
| `README.md` | This text: what I did, what happened, and what help I used. |

The trained model is not in this repository. It is uploaded to itslearning, as the assignment asks.

## The task

Train a program that lands a small ship in the game Lunar Lander (`LunarLander-v3` from the package Gymnasium).

- The game gives the program 8 numbers at every step: where the ship is, how fast it moves, how much it leans, and if the legs touch the ground.
- The program answers with one of 4 actions: do nothing, left engine, main engine, right engine.
- The game gives points. A safe landing gives +100 and a crash gives -100. Using the engines costs a few points.
- The Gymnasium documentation counts an average of 200 points as solving the game.

## The method: Deep Q-learning (DQN)

I used the Deep Q-learning code from the course lecture `L5b-RL_Value_methods.ipynb` and fitted it to Lunar Lander.

How it works, in short:

1. A small neural network looks at the 8 numbers and gives one number for each action, a Q-value. The Q-value is the network's guess of how many points that action will give in the end.
2. The ship takes the action with the highest Q-value. In the beginning it often takes a random action, to try things out. The chance of a random action is called epsilon, and it gets smaller during training.
3. Every step is saved in a memory, the replay buffer.
4. The network learns from the memory: it compares its guess with what really happened and changes its weights a little (MSE loss).
5. This is repeated for many games.

### What I changed in the lecture code for Lunar Lander

| Where | Lecture (CartPole) | My lab (Lunar Lander) | Why |
|---|---|---|---|
| First layer of the network | `nn.Linear(4, 32)` | `nn.Linear(8, 32)` | The observation has 8 numbers |
| Last layer of the network | `nn.Linear(32, 2)` | `nn.Linear(32, 4)` | There are 4 actions |
| The random action | `torch.randint(2, ...)` | `torch.randint(4, ...)` | There are 4 actions |
| The game | `"CartPole-v1"` | `"LunarLander-v3"` | Another game |

Later additions to the training loop:

- The model is saved after every 100th game (`lunar_dqn_100.pth`, `lunar_dqn_200.pth`, ...).
- A new setting, `train_steps`: how many times the network learns from the memory after each game. In the lecture code this happens once per game.

## What I did, step by step

1. **Set up the game.** I opened a notebook in Google Colab, installed `gymnasium[box2d]` (version 1.4.0) and created the game `LunarLander-v3`. I looked at what the game gives back: 8 numbers, and an action space with 4 actions. I took one random step to see the reward.
2. **Measured a baseline.** I let the ship play 10 games with random actions and printed the average, the worst and the best score. I also made a film of one random game.
3. **Fitted the lecture code to Lunar Lander.** I read the Deep Q-learning code in lecture L5b and found the four places that had to change (see the table above). My first try gave the error `mat1 and mat2 shapes cannot be multiplied (1x8 and 4x32)`, because the network still had the CartPole numbers. I fixed the sizes.
4. **First training, with the lecture settings.** 1000 games. I drew the learning curve and filmed the ship. It did not learn: the scores got worse after about game 400, and the ship crashed after about 85 steps.
5. **Saved the model during training.** I added two lines to the training loop, so the model is saved after every 100th game.
6. **Experiments.** I changed one setting at a time, trained 1000 games each time, and compared the numbers and the curves (see the table under Results).
7. **Watched the ship.** After experiment 2 I filmed the saved model. It stayed in the air much longer but flew out of the picture.
8. **Tested the saved models.** After experiment 3 I let four saved models play 20 games each with no random actions, and compared them. The best one was the model saved after game 900.
9. **Chose a goal.** I decided to try for an average of 200 points, and ran experiment 4 with a bigger network. It was worse than experiment 3.
10. **Lost the best model and trained again.** The files of experiment 4 were written over the files of experiment 3. I ran experiment 3 one more time, tested four saved models, and saved the best one (`lunar_dqn_400.pth`) on my computer at once.
11. **Finished.** I hand in `lunar_dqn_400.pth`.

## How to run it

1. Open `lunar_lander.ipynb` in Google Colab.
2. Run all cells from the top. The first cells install `gymnasium[box2d]`.
3. The training cell prints the game number and the score of each game. The cell after it draws the learning curve.

## Results

### Baseline: a ship that acts by chance

Before any training I let the ship take random actions. Over 10 games it got an average between about -165 and -216 points in different runs. Every game ended in a crash. This is the level the trained network has to beat.

### My experiments

I changed one setting at a time and looked at the learning curve (the score of each game during training).

| Experiment | What I changed | Average | Worst | Best | What the curve did |
|---|---|---|---|---|---|
| 0 | Lecture settings: `lr=0.06`, one learning step per game | - | about -3300 | - | No learning. From about game 400 there were deep drops. |
| 1 | `lr=0.001` | -201 | -690 | +217 | Calmer, no more deep drops, but still flat around -200. No learning. |
| 2 | `train_steps=50`, `lr=0.001` | -91 | -500 | +220 | Better than random: most games between -50 and -100. Some bad games down to -500 between game 250 and 420. The curve does not keep climbing. No landing. |
| 3 | `discount_factor=0.99`, `train_steps=50`, `lr=0.001` | -24 | -478 | +281 | The curve climbs. From about game 400 many games reach about +200. There are still bad games in between, down to -200 and one near -470. |
| 4 | 64 neurons in each hidden layer (before 32), the rest as experiment 3 | -80 | -554 | +197 | Worse than experiment 3. The curve is flat, most games between -50 and -100, with one good game. No landing. |
| 3 again | The same settings as experiment 3 (32 neurons), a second run | -84 | -454 | +277 | Less good than the first run. Best in the middle, around game 350 to 700, then it falls back to about -100. |

Each experiment keeps the changes from the experiments before it.

Why these changes:

- **Experiment 1, smaller learning rate.** With `lr=0.06` the network changed its weights too much at every step, and the scores fell to -3000.
- **Experiment 2, more learning steps.** With one learning step per game the network only learned about 970 times in the whole training, while the memory held about 100,000 steps.
- **Experiment 3, higher discount factor.** The big reward for landing comes at the very end. With 0.95 a reward 100 steps away counts as only 0.006 of its value, with 0.99 as 0.37. So with 0.99 the ship can "see" the landing from far away.
- **Experiment 4, bigger network.** The ship has to do two things at once, stay in the air and steer to the flags. A bigger network can hold a more detailed rule.

The learning curve of my best run, experiment 3 (my own screenshot from Colab):

![Learning curve of experiment 3](images/experiment3_learning_curve.png)

The notebook itself shows the outputs of the last run, the second run of experiment 3.

### Test of the saved models

After experiment 3 I tested four saved models. Each one played 20 games with no random actions (epsilon 0).

| Model | Average | Worst | Best |
|---|---|---|---|
| Random actions (baseline, 10 games) | -205 | -373 | -100 |
| `lunar_dqn_700.pth` | -70 | -146 | +226 |
| `lunar_dqn_800.pth` | -56 | -99 | +2 |
| `lunar_dqn_900.pth` | **+65** | -140 | +245 |
| `lunar_dqn_1000.pth` | +2 | -88 | +180 |

The model saved after game 900 was the best one, not the last one.

**I lost this model.** When I ran experiment 4, the new files got the same names and were written over the old ones in Colab, and I had not saved the good file on my computer. So I ran experiment 3 one more time with the same settings and tested again:

| Model (second run) | Average | Worst | Best |
|---|---|---|---|
| `lunar_dqn_400.pth` | **-37** | -170 | +93 |
| `lunar_dqn_500.pth` | -59 | -102 | -14 |
| `lunar_dqn_600.pth` | -60 | -123 | +211 |
| `lunar_dqn_700.pth` | -129 | -210 | -70 |

I chose these four because the learning curve of the second run was best in the middle. The best one was the model saved after game 400.

### What I call success

My rule: the model is a success if it gets an **average of 200 points over 20 test games with no random actions**. This is the level the Gymnasium documentation calls solved.

**Result: I did not reach it.** My best model was `lunar_dqn_900.pth` from the first run of experiment 3, with +65 on average. It landed in some games (best +245), but it was not at 200, and I lost the file. Experiment 4 with a bigger network was worse.

**The model I hand in is `lunar_dqn_400.pth`** from the second run of experiment 3. In the test it gets -37 on average over 20 games. That is clearly better than random play (-205), but it does not land the ship in a reliable way. It was trained with 32 neurons in each hidden layer, so the `DQN` class must have 32 neurons to load it.

What this shows: the same settings gave +65 in one run and -37 in the next. The training has a lot of chance in it, and one run is not enough to judge a setting.

### Film of the trained ship

| Ship | Steps before the game ended | What I saw in the film |
|---|---|---|
| Random actions | 66 to 77 | Falls and crashes quickly. |
| Experiment 0 | 84 to 86 | Crashes quickly. |
| Experiment 2 | 249 | Starts at the top, moves to the right side and flies out of the picture. It stays in the air much longer, but it does not land. |
## What I learned

1. **The settings matter more than the code.** The same code did not learn at all with the CartPole settings from the lecture. It started to learn when I changed three numbers.
2. **The ship needs many lessons.** With one learning step per game nothing happened. With 50 steps per game the scores got better.
3. **The discount factor decides how far the ship "sees".** With 0.95 it only learned to stay in the air. With 0.99 it could also learn from the landing at the end.
4. **A bigger network is not always better.** With 64 neurons the result was worse than with 32.
5. **The same settings do not give the same result twice.** One run gave +65 and the next gave -37. One run is not enough to judge.
6. **The last model is not always the best one.** I had to test the saved models to find the best.
7. **Save the good file at once.** I lost my best model because the next training wrote over it.
8. **Look at the film, not only at the number.** The score said "better", but the film showed that the ship flew out of the picture.

## Help and sources

The assignment says that reused code and the use of AI must be disclosed. This is what I used:

- **Course lectures (teacher's code).** The Deep Q-learning code (the network, the replay buffer, the training step and the training loop) is from `L5b-RL_Value_methods.ipynb`. The function that shows a game as a film is from `L5c-ProximalPolicyOptimization.ipynb`. The way of saving and loading a model is from `L4b-Transfer_learning.ipynb`.
- **Gymnasium documentation**, page "Lunar Lander", for the rules and the points of the game.
- **An AI assistant (Claude, from Anthropic).** I used it as a tutor during the whole lab. It explained the concepts and the lecture code step by step and checked my notebook. It gave me the set-up cells (installing the game, the random ship, the film and the plot cells). It suggested all four experiments (learning rate, `train_steps`, discount factor, network size) and explained why. It wrote the code for `train_steps`, for saving the model every 100th game, and the cell that tests a saved model over 20 games. It made the first upload to GitHub for me. It also wrote the headings and short texts in the notebook, set up the experiment table, and wrote the first draft of this README from my results, which I then read and changed.
- **My own work.** I typed and ran everything in Google Colab myself, made the changes that fit the lecture code to Lunar Lander, changed the settings for each experiment, ran the training, tested the saved models, watched the films and described what I saw, and chose the success rule.
