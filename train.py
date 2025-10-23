import os
import cProfile
import pstats
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.datasets import make_classification

# Define the output directory
output_dir = 'model'

def train_model():
    """
    Trains a simple model and saves it.
    """
    print("--- Starting Model Training ---")
    
    # 1. Create simple dummy data
    X, y = make_classification(n_samples=1000, n_features=20, n_informative=10, n_redundant=5, random_state=42)
    
    # 2. Initialize and train the model
    model = LogisticRegression(solver='liblinear')
    model.fit(X, y)
    
    # 3. Create the output directory if it doesn't exist
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    # 4. Save the trained model
    model_path = os.path.join(output_dir, 'model.joblib')
    joblib.dump(model, model_path)
    
    print(f"--- Model saved to {model_path} ---")

def profile_training():
    """
    Runs the training function under cProfile and saves the stats.
    """
    print("--- Starting Profiling ---")
    
    # 1. Define profiler and stats file paths
    profiler = cProfile.Profile()
    stats_file = os.path.join(output_dir, 'training_stats.txt')
    
    # 2. Run the training function inside the profiler
    profiler.enable()
    train_model()
    profiler.disable()
    
    print(f"--- Profiling complete. Saving stats to {stats_file} ---")
    
    # 3. Save the profiling stats to a text file
    with open(stats_file, 'w') as f:
        # Sort stats by 'cumulative' time spent in the function
        ps = pstats.Stats(profiler, stream=f).sort_stats('cumulative')
        ps.print_stats()

if __name__ == "__main__":
    # Ensure the output dir exists before profiling
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    profile_training()
    print("--- Script Finished ---")
