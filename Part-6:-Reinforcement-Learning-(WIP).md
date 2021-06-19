## What is [Reinforcement Learning](https://en.wikipedia.org/wiki/Reinforcement_learning) in ML?

Reinforcement learning is learning what to do and map situations to actions that lead to the maximized numerical reward signal. The learner is not given an idea of the actions to take but instead "learns" to discover which action to take that yields the maximum reward. 

<img src="https://www.kdnuggets.com/images/reinforcement-learning-fig1-700.jpg" width="300" height="auto" />
<img src="https://cdn.analyticsvidhya.com/wp-content/uploads/2017/01/17073146/RL21.png" width="300" height="auto" />

(Source: [Shweta Bhatt, n.d.](https://www.kdnuggets.com/2018/03/5-things-reinforcement-learning.html))
(Source: [Faizan Shaikh, 2017](https://www.analyticsvidhya.com/blog/2017/01/introduction-to-reinforcement-learning-implementation/))

Take for example situation where a child is learning to walk. The first thing the child will do is to observe how their parent is walking (e.g. taking a step at a time in order to walk). Grasping this concept, the child tries to replicate that action, but soon he/she realizes that he/she has to stand up. So despite staggering and slipping, it is determined to get up. Then comes another challenge, where the task is to remain still, so it clutches to find support to manage to stay standing. Going back to the actual task, the child starts walking and has to keep many things in mind (e.g. balancing the body weight, deciding which foot to put next, etc.).

Now let's formalize the above example, where the **problem statement** is to walk, the child is the **agent** trying to manipulate the **environment** (the surface which the child walks) by taking **actions** (e.g. walking, standing, balancing), and he/she tries to go from **one state** (e.g. moving forward one step at a time) to get a **reward** (e.g. chocolate) if he/she accomplishes a submodule of the task (e.g. taking a couple of steps), and does not receive any reward if he/she fails to walk.

### Why does it differ from Supervised and Unsupervised learning?

In supervised learning, there is an external "supervisor" who shares with the agent on who to complete the task, but for reinforcement learning, there are problems which are combinations of subtasks that the agent can perform to achieve the objective. Although there is a mapping between input and output, it differs as reinforcement learning provides a reward function that acts as feedback as opposed to supervised learning.

In unsupervised learning, there isn't a mapping from input to output, and the unsupervised learning algorithm objective is to find patterns in the data set, whereas reinforcement learning is about building a "knowledge graph" based on the constant feedback received from the reward function (positive or negative).

### Terms in Reinforcement learning

- **Agent**: Entity that perceives and explores the environment and acts upon it.
- **Environment**: Situation in which the agent is present or surrounded by and learns from. It is assumed as a stochastic environment which means it is random in nature.
- **Action**: Actions that are moves taken by the agent within the environment.
- **State**: Situation returned by the environment after each action taken by the agent.
- **Reward**: Feedback returned to the agent from the environment to evaluate the action of the agent.
- **Policy**: Strategy applied by the agent for the next action based on the current state.
- **Value**: Expected long-term return with discount factor opposed to the short-term reward.
- **Q-Value**: Similar to Value but takes an additional parameter (e.g. current action).
- *Discount**: Extra factor to reduce long-term reward (e.g. if the agent is a robot, there could be a probability the robot is switched off, so the robot would be short-sighted and would not be able to optimize the sum reward but the discounted sum reward).




