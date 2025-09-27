import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import multivariate_normal
from scipy.io import wavfile
import librosa
import warnings
warnings.filterwarnings('ignore')

class HMM:
    """
    Hidden Markov Model implementation for speech recognition
    """
    
    def __init__(self, n_states, n_observations):
        """
        Initialize HMM with given number of states and observations
        
        Args:
            n_states: Number of hidden states
            n_observations: Number of possible observations (for discrete HMM)
        """
        self.n_states = n_states
        self.n_observations = n_observations
        
        # Initialize transition matrix A (n_states x n_states)
        self.A = np.random.rand(n_states, n_states)
        self.A = self.A / self.A.sum(axis=1, keepdims=True)
        
        # Initialize observation matrix B (n_states x n_observations)
        self.B = np.random.rand(n_states, n_observations)
        self.B = self.B / self.B.sum(axis=1, keepdims=True)
        
        # Initialize initial state distribution π
        self.pi = np.random.rand(n_states)
        self.pi = self.pi / self.pi.sum()
        
    def forward(self, observations):
        """
        Forward algorithm for computing forward probabilities
        
        Args:
            observations: Sequence of observations
            
        Returns:
            alpha: Forward probabilities
            log_likelihood: Log likelihood of the observation sequence
        """
        T = len(observations)
        alpha = np.zeros((T, self.n_states))
        
        # Initialize
        alpha[0] = self.pi * self.B[:, observations[0]]
        
        # Forward pass
        for t in range(1, T):
            for j in range(self.n_states):
                alpha[t, j] = np.sum(alpha[t-1] * self.A[:, j]) * self.B[j, observations[t]]
        
        log_likelihood = np.log(np.sum(alpha[T-1]))
        return alpha, log_likelihood
    
    def backward(self, observations):
        """
        Backward algorithm for computing backward probabilities
        
        Args:
            observations: Sequence of observations
            
        Returns:
            beta: Backward probabilities
        """
        T = len(observations)
        beta = np.zeros((T, self.n_states))
        
        # Initialize
        beta[T-1] = 1
        
        # Backward pass
        for t in range(T-2, -1, -1):
            for i in range(self.n_states):
                beta[t, i] = np.sum(self.A[i, :] * self.B[:, observations[t+1]] * beta[t+1])
        
        return beta
    
    def viterbi(self, observations):
        """
        Viterbi algorithm for finding the most likely state sequence
        
        Args:
            observations: Sequence of observations
            
        Returns:
            path: Most likely state sequence
            prob: Probability of the path
        """
        T = len(observations)
        delta = np.zeros((T, self.n_states))
        psi = np.zeros((T, self.n_states), dtype=int)
        
        # Initialize
        delta[0] = self.pi * self.B[:, observations[0]]
        
        # Forward pass
        for t in range(1, T):
            for j in range(self.n_states):
                delta[t, j] = np.max(delta[t-1] * self.A[:, j]) * self.B[j, observations[t]]
                psi[t, j] = np.argmax(delta[t-1] * self.A[:, j])
        
        # Backtrack
        path = np.zeros(T, dtype=int)
        path[T-1] = np.argmax(delta[T-1])
        
        for t in range(T-2, -1, -1):
            path[t] = psi[t+1, path[t+1]]
        
        prob = np.max(delta[T-1])
        return path, prob
    
    def baum_welch(self, observations, max_iter=100, tol=1e-6):
        """
        Baum-Welch algorithm for parameter estimation
        
        Args:
            observations: Sequence of observations
            max_iter: Maximum number of iterations
            tol: Convergence tolerance
        """
        T = len(observations)
        
        for iteration in range(max_iter):
            # E-step: Forward-backward
            alpha, log_likelihood = self.forward(observations)
            beta = self.backward(observations)
            
            # Compute gamma (state probabilities)
            gamma = alpha * beta
            gamma = gamma / gamma.sum(axis=1, keepdims=True)
            
            # Compute xi (state transition probabilities)
            xi = np.zeros((T-1, self.n_states, self.n_states))
            for t in range(T-1):
                for i in range(self.n_states):
                    for j in range(self.n_states):
                        xi[t, i, j] = alpha[t, i] * self.A[i, j] * \
                                     self.B[j, observations[t+1]] * beta[t+1, j]
                xi[t] = xi[t] / xi[t].sum()
            
            # M-step: Update parameters
            # Update initial state distribution
            self.pi = gamma[0]
            
            # Update transition matrix
            for i in range(self.n_states):
                for j in range(self.n_states):
                    self.A[i, j] = xi[:, i, j].sum() / gamma[:-1, i].sum()
            
            # Update observation matrix
            for i in range(self.n_states):
                for j in range(self.n_observations):
                    numerator = sum(gamma[t, i] for t in range(T) if observations[t] == j)
                    denominator = gamma[:, i].sum()
                    self.B[i, j] = numerator / denominator
            
            # Check convergence
            if iteration > 0 and abs(log_likelihood - prev_log_likelihood) < tol:
                break
            prev_log_likelihood = log_likelihood
            
        return log_likelihood

class GaussianHMM:
    """
    Gaussian Hidden Markov Model for continuous observations
    """
    
    def __init__(self, n_states, n_features):
        """
        Initialize Gaussian HMM
        
        Args:
            n_states: Number of hidden states
            n_features: Number of features in observations
        """
        self.n_states = n_states
        self.n_features = n_features
        
        # Initialize parameters
        self.A = np.random.rand(n_states, n_states)
        self.A = self.A / self.A.sum(axis=1, keepdims=True)
        
        self.pi = np.random.rand(n_states)
        self.pi = self.pi / self.pi.sum()
        
        # Gaussian parameters
        self.means = np.random.rand(n_states, n_features)
        self.covs = np.array([np.eye(n_features) for _ in range(n_states)])
        
    def observation_probability(self, observation, state):
        """
        Compute observation probability for a given state
        """
        return multivariate_normal.pdf(observation, self.means[state], self.covs[state])
    
    def forward(self, observations):
        """
        Forward algorithm for Gaussian HMM
        """
        T = len(observations)
        alpha = np.zeros((T, self.n_states))
        
        # Initialize
        for i in range(self.n_states):
            alpha[0, i] = self.pi[i] * self.observation_probability(observations[0], i)
        
        # Forward pass
        for t in range(1, T):
            for j in range(self.n_states):
                alpha[t, j] = np.sum(alpha[t-1] * self.A[:, j]) * \
                             self.observation_probability(observations[t], j)
        
        return alpha
    
    def viterbi(self, observations):
        """
        Viterbi algorithm for Gaussian HMM
        """
        T = len(observations)
        delta = np.zeros((T, self.n_states))
        psi = np.zeros((T, self.n_states), dtype=int)
        
        # Initialize
        for i in range(self.n_states):
            delta[0, i] = self.pi[i] * self.observation_probability(observations[0], i)
        
        # Forward pass
        for t in range(1, T):
            for j in range(self.n_states):
                probs = delta[t-1] * self.A[:, j]
                delta[t, j] = np.max(probs) * self.observation_probability(observations[t], j)
                psi[t, j] = np.argmax(probs)
        
        # Backtrack
        path = np.zeros(T, dtype=int)
        path[T-1] = np.argmax(delta[T-1])
        
        for t in range(T-2, -1, -1):
            path[t] = psi[t+1, path[t+1]]
        
        return path

class SpeechRecognitionHMM:
    """
    Speech Recognition system using HMMs
    """
    
    def __init__(self, vocabulary, n_states_per_word=5):
        """
        Initialize speech recognition system
        
        Args:
            vocabulary: List of words to recognize
            n_states_per_word: Number of HMM states per word
        """
        self.vocabulary = vocabulary
        self.n_states_per_word = n_states_per_word
        self.word_models = {}
        
        # Initialize HMM for each word
        for word in vocabulary:
            self.word_models[word] = GaussianHMM(n_states_per_word, 13)  # 13 MFCC features
    
    def extract_features(self, audio_file):
        """
        Extract MFCC features from audio file
        
        Args:
            audio_file: Path to audio file or audio data
            
        Returns:
            features: MFCC features
        """
        if isinstance(audio_file, str):
            # Load audio file
            y, sr = librosa.load(audio_file, sr=16000)
        else:
            y, sr = audio_file, 16000
        
        # Extract MFCC features
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
        
        # Add delta and delta-delta features
        delta = librosa.feature.delta(mfcc)
        delta2 = librosa.feature.delta(mfcc, order=2)
        
        # Combine features
        features = np.vstack([mfcc, delta, delta2])
        
        return features.T  # Return as (time, features)
    
    def train_word_model(self, word, training_data):
        """
        Train HMM for a specific word
        
        Args:
            word: Word to train
            training_data: List of feature sequences for the word
        """
        model = self.word_models[word]
        
        # Simple training: use first sample to initialize means
        if training_data:
            sample = training_data[0]
            n_frames = len(sample)
            
            # Initialize means by dividing the sample into equal segments
            for i in range(model.n_states):
                start_idx = i * n_frames // model.n_states
                end_idx = (i + 1) * n_frames // model.n_states
                if end_idx > start_idx:
                    model.means[i] = np.mean(sample[start_idx:end_idx], axis=0)
        
        # In practice, you would use Baum-Welch here with all training samples
        print(f"Trained model for word: {word}")
    
    def recognize(self, features):
        """
        Recognize speech from features
        
        Args:
            features: MFCC feature sequence
            
        Returns:
            recognized_word: Most likely word
            confidence: Confidence score
        """
        best_word = None
        best_score = -np.inf
        
        for word in self.vocabulary:
            model = self.word_models[word]
            
            # Compute forward probabilities
            alpha = model.forward(features)
            
            # Compute likelihood
            likelihood = np.log(np.sum(alpha[-1]))
            
            if likelihood > best_score:
                best_score = likelihood
                best_word = word
        
        # Simple confidence measure
        confidence = np.exp(best_score)
        
        return best_word, confidence

def demonstrate_hmm():
    """
    Demonstrate HMM functionality with synthetic data
    """
    print("=== HMM Demonstration ===")
    
    # Create synthetic observation sequence
    np.random.seed(42)
    true_states = [0, 0, 1, 1, 2, 2, 1, 0, 0]
    observations = [0, 1, 2, 2, 3, 3, 2, 1, 0]
    
    print(f"True states: {true_states}")
    print(f"Observations: {observations}")
    
    # Create and train HMM
    hmm = HMM(n_states=3, n_observations=4)
    
    # Train with Baum-Welch
    log_likelihood = hmm.baum_welch(observations)
    print(f"\nTrained HMM with log-likelihood: {log_likelihood:.4f}")
    
    # Test Viterbi algorithm
    predicted_states, prob = hmm.viterbi(observations)
    print(f"Predicted states: {predicted_states}")
    print(f"Viterbi probability: {prob:.6f}")
    
    # Accuracy
    accuracy = np.mean(np.array(true_states) == predicted_states)
    print(f"State prediction accuracy: {accuracy:.2f}")
    
    return hmm

def create_synthetic_speech_data():
    """
    Create synthetic speech data for demonstration
    """
    print("\n=== Creating Synthetic Speech Data ===")
    
    # Simulate MFCC features for different words
    np.random.seed(42)
    
    words = ['hello', 'world', 'speech', 'recognition']
    synthetic_data = {}
    
    for word in words:
        # Create synthetic MFCC features
        n_frames = np.random.randint(20, 40)  # Variable length
        features = np.random.randn(n_frames, 13)  # 13 MFCC coefficients
        
        # Add some structure (different words have different patterns)
        word_pattern = hash(word) % 100 / 100.0
        features += word_pattern * np.ones((n_frames, 13))
        
        synthetic_data[word] = [features]  # List of training samples
    
    return synthetic_data

def demonstrate_speech_recognition():
    """
    Demonstrate speech recognition system
    """
    print("\n=== Speech Recognition Demonstration ===")
    
    # Create synthetic data
    synthetic_data = create_synthetic_speech_data()
    vocabulary = list(synthetic_data.keys())
    
    # Initialize speech recognition system
    sr_system = SpeechRecognitionHMM(vocabulary)
    
    # Train word models
    for word in vocabulary:
        sr_system.train_word_model(word, synthetic_data[word])
    
    # Test recognition
    print("\nTesting recognition:")
    for word in vocabulary:
        test_features = synthetic_data[word][0]  # Use training data as test
        recognized_word, confidence = sr_system.recognize(test_features)
        
        print(f"True word: {word:12} | Recognized: {recognized_word:12} | "
              f"Confidence: {confidence:.6f}")

def plot_hmm_analysis(hmm):
    """
    Plot HMM analysis results
    """
    print("\n=== Plotting HMM Analysis ===")
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Plot transition matrix
    im1 = axes[0, 0].imshow(hmm.A, cmap='Blues', aspect='auto')
    axes[0, 0].set_title('Transition Matrix A')
    axes[0, 0].set_xlabel('To State')
    axes[0, 0].set_ylabel('From State')
    plt.colorbar(im1, ax=axes[0, 0])
    
    # Plot observation matrix
    im2 = axes[0, 1].imshow(hmm.B, cmap='Reds', aspect='auto')
    axes[0, 1].set_title('Observation Matrix B')
    axes[0, 1].set_xlabel('Observation')
    axes[0, 1].set_ylabel('State')
    plt.colorbar(im2, ax=axes[0, 1])
    
    # Plot initial state distribution
    axes[1, 0].bar(range(hmm.n_states), hmm.pi)
    axes[1, 0].set_title('Initial State Distribution π')
    axes[1, 0].set_xlabel('State')
    axes[1, 0].set_ylabel('Probability')
    
    # Plot state transition graph
    axes[1, 1].set_title('State Transition Diagram')
    for i in range(hmm.n_states):
        for j in range(hmm.n_states):
            if hmm.A[i, j] > 0.1:  # Only show significant transitions
                axes[1, 1].annotate('', xy=(j, 0), xytext=(i, 0),
                                   arrowprops=dict(arrowstyle='->', 
                                                 alpha=hmm.A[i, j],
                                                 lw=hmm.A[i, j]*5))
    
    axes[1, 1].scatter(range(hmm.n_states), [0]*hmm.n_states, s=200, c='red')
    for i in range(hmm.n_states):
        axes[1, 1].text(i, 0.1, f'S{i}', ha='center', va='bottom')
    
    axes[1, 1].set_xlim(-0.5, hmm.n_states-0.5)
    axes[1, 1].set_ylim(-0.5, 0.5)
    axes[1, 1].set_xlabel('State')
    axes[1, 1].set_yticks([])
    
    plt.tight_layout()
    plt.show()

def main():
    """
    Main function to run the complete demonstration
    """
    print("Hidden Markov Models for Speech Recognition")
    print("=" * 50)
    
    # Demonstrate basic HMM functionality
    trained_hmm = demonstrate_hmm()
    
    # Demonstrate speech recognition
    demonstrate_speech_recognition()
    
    # Plot analysis
    plot_hmm_analysis(trained_hmm)
    
    print("\n=== Implementation Notes ===")
    print("1. This implementation includes both discrete and continuous HMMs")
    print("2. The Baum-Welch algorithm is used for parameter estimation")
    print("3. The Viterbi algorithm finds the most likely state sequence")
    print("4. For real speech recognition, you would need:")
    print("   - Proper audio preprocessing")
    print("   - More sophisticated feature extraction")
    print("   - Larger training datasets")
    print("   - More advanced HMM topologies")
    print("   - Integration with language models")

if __name__ == "__main__":
    main()