# ==================================================  # Marks the start of the required module header.
# Script Name : restaurant_recommender.py  # Names the restaurant recommender module.
# Owner       : Ganesh Sharma  # Identifies the project owner.
# Purpose     : Evaluate item-based restaurant recommendations  # States the module's job.
# Used In     : Part C Commit 10 customer intelligence workflow  # Shows where the module is used.
# ==================================================  # Marks the end of the required module header.

import os  # Builds paths relative to the project folder.

import numpy as np  # Calculates predictions, sparsity, and RMSE.
import pandas as pd  # Reads ratings and builds the user-item matrix.
from sklearn.metrics.pairwise import cosine_similarity  # Calculates similarities between restaurants.
from sklearn.model_selection import train_test_split  # Splits rating rows as required.

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # Finds the repository root.
INTERACTIONS_PATH = os.path.join(ROOT_DIR, "data", "interactions.csv")  # Points to the existing rating data.
REQUIRED_COLUMNS = ["user_id", "restaurant_id", "rating"]  # Lists the required interaction columns.
TARGET_USERS = [1, 2, 3]  # Lists the users that need final recommendations.
MAX_NEIGHBORS = 10  # Limits each rating prediction to ten neighbors.
RANDOM_SEED = 42  # Makes the rating holdout repeatable.


def validate_interactions(interactions):  # Checks identifiers, ratings, and duplicate user-item pairs.
    missing = [column for column in REQUIRED_COLUMNS if column not in interactions.columns]  # Finds missing input columns.
    assert not missing, f"Interaction data is missing columns: {missing}"  # Stops with a clear missing-column message.
    assert not interactions.empty and not interactions[REQUIRED_COLUMNS].isna().any().any(), "Interaction data is empty or incomplete."  # Requires complete rating rows.
    assert not interactions.duplicated(["user_id", "restaurant_id"]).any(), "A user has duplicate ratings for one restaurant."  # Protects matrix pivoting.
    assert interactions["rating"].between(1, 5).all(), "Ratings must be between one and five."  # Checks the known rating scale.


def load_interactions():  # Reads and validates the existing rating rows.
    interactions = pd.read_csv(INTERACTIONS_PATH)  # Reads the provided interaction file.
    validate_interactions(interactions)  # Confirms IDs and ratings can be used.
    return interactions  # Returns the original rating rows without modification.


def calculate_sparsity(interactions):  # Calculates the percentage of possible user-restaurant ratings that are missing.
    user_count = interactions["user_id"].nunique()  # Counts users who have at least one rating.
    restaurant_count = interactions["restaurant_id"].nunique()  # Counts restaurants present in the rating data.
    possible_pairs = user_count * restaurant_count  # Calculates every possible user-restaurant pair.
    return {"user_count": user_count, "restaurant_count": restaurant_count, "observed_ratings": len(interactions), "possible_pairs": possible_pairs, "sparsity": 1 - len(interactions) / possible_pairs}  # Returns measured matrix counts.


def split_rating_rows(interactions):  # Holds out 20 percent of ratings using the requested seed.
    train, test = train_test_split(interactions, test_size=0.20, random_state=RANDOM_SEED)  # Splits rating rows without grouping users.
    return train.reset_index(drop=True), test.reset_index(drop=True)  # Gives both partitions clean row indexes.


def build_centered_matrix(interactions, user_means):  # Builds a training-only user-item matrix and mean-centers observed ratings.
    ratings = interactions.pivot(index="user_id", columns="restaurant_id", values="rating")  # Makes users rows and restaurants columns.
    centered = ratings.sub(user_means, axis=0).fillna(0.0)  # Centers known ratings and sets unknown entries to zero.
    return ratings, centered  # Returns observed ratings and the centered matrix.


def build_user_ratings(interactions):  # Stores each observed rating for quick neighbor lookup.
    return {int(user): dict(zip(group["restaurant_id"].astype(int), group["rating"].astype(float))) for user, group in interactions.groupby("user_id")}  # Keeps only ratings from the fitted data.


def fit_item_model(interactions):  # Fits user means and item cosine similarities on the supplied ratings only.
    global_mean = float(interactions["rating"].mean())  # Calculates the training global mean.
    user_means = interactions.groupby("user_id")["rating"].mean()  # Calculates each fitted user's mean rating.
    ratings, centered = build_centered_matrix(interactions, user_means)  # Builds the mean-centered user-restaurant matrix.
    similarities = pd.DataFrame(cosine_similarity(centered.T), index=ratings.columns, columns=ratings.columns)  # Calculates restaurant cosine similarity.
    return {"global_mean": global_mean, "user_means": user_means, "ratings": ratings, "similarities": similarities, "restaurant_ids": list(ratings.columns), "user_ratings": build_user_ratings(interactions)}  # Returns a reusable item model.


def similarity_value(model, target_restaurant, rated_restaurant):  # Reads a similarity or returns zero for an unseen item.
    similarities = model["similarities"]  # Gets similarities fitted from the training ratings.
    if target_restaurant not in similarities.index or rated_restaurant not in similarities.columns: return 0.0  # Uses no neighbor for an unseen restaurant.
    return float(similarities.loc[target_restaurant, rated_restaurant])  # Returns the fitted item-item similarity.


def find_neighbors(model, user_id, target_restaurant):  # Selects up to ten positive-similarity restaurants rated by the user.
    user_mean = float(model["user_means"].get(user_id, model["global_mean"]))  # Uses the global mean for a new user.
    ratings = model["user_ratings"].get(user_id, {})  # Gets only ratings known by this fitted model.
    candidates = [(similarity_value(model, target_restaurant, restaurant), int(restaurant), rating - user_mean) for restaurant, rating in ratings.items() if similarity_value(model, target_restaurant, restaurant) > 0]  # Keeps positive similarities only.
    return sorted(candidates, key=lambda row: (-row[0], row[1]))[:MAX_NEIGHBORS]  # Sorts by similarity and then smaller restaurant ID.


def neighbor_adjustment(neighbors):  # Calculates the specified absolute-similarity-weighted adjustment.
    numerator = sum(similarity * deviation for similarity, _, deviation in neighbors)  # Adds similarity-weighted user deviations.
    denominator = sum(abs(similarity) for similarity, _, _ in neighbors)  # Uses the sum of absolute similarities.
    return numerator / denominator  # Returns the weighted adjustment.


def predict_rating(model, user_id, target_restaurant):  # Predicts a rating using the required item-based formula and fallbacks.
    user_mean = float(model["user_means"].get(user_id, model["global_mean"]))  # Uses global training mean for a new user.
    neighbors = find_neighbors(model, user_id, target_restaurant)  # Finds positive-similarity ratings only.
    if not neighbors: return user_mean  # Falls back to the user's mean or the global mean.
    return user_mean + neighbor_adjustment(neighbors)  # Adds the specified weighted neighbor adjustment.


def calculate_rmse(actual, predicted):  # Calculates root mean squared error for held-out ratings.
    return float(np.sqrt(np.mean((np.asarray(actual) - np.asarray(predicted)) ** 2)))  # Returns RMSE from real predictions.


def global_mean_rmse(train, test):  # Measures the global training-mean baseline on held-out ratings.
    prediction = np.full(len(test), train["rating"].mean(), dtype=float)  # Predicts the training mean for every test row.
    return calculate_rmse(test["rating"], prediction)  # Calculates baseline test RMSE.


def item_model_rmse(train, test):  # Measures item-based predictions on the same held-out ratings.
    model = fit_item_model(train)  # Fits user means and similarities using training ratings only.
    predicted = [predict_rating(model, int(row.user_id), int(row.restaurant_id)) for row in test.itertuples()]  # Predicts each held-out rating.
    return calculate_rmse(test["rating"], predicted)  # Calculates item-based test RMSE.


def evaluate_holdout(interactions):  # Compares global and item-based predictors on one shared test split.
    train, test = split_rating_rows(interactions)  # Holds out the same rating rows for both models.
    baseline = global_mean_rmse(train, test)  # Evaluates the training-only global mean.
    item_based = item_model_rmse(train, test)  # Evaluates training-only user means and item similarities.
    return train, test, {"global_mean_rmse": baseline, "item_based_rmse": item_based}  # Returns the split and measured comparison.


def recommend_for_user(model, interactions, user_id):  # Creates five unrated restaurant recommendations for one user.
    already_rated = set(interactions.loc[interactions["user_id"] == user_id, "restaurant_id"].astype(int))  # Excludes all known ratings.
    candidates = [int(restaurant) for restaurant in model["restaurant_ids"] if int(restaurant) not in already_rated]  # Keeps eligible restaurants only.
    ranked = [{"restaurant_id": restaurant, "predicted_rating": round(predict_rating(model, user_id, restaurant), 6)} for restaurant in candidates]  # Rounds scores before ordering.
    top_five = sorted(ranked, key=lambda row: (-row["predicted_rating"], row["restaurant_id"]))[:5]  # Sorts rounded score then restaurant ID.
    return add_recommendation_ranks(validate_five_recommendations(top_five, user_id))  # Checks and numbers the five final rows.


def validate_five_recommendations(rows, user_id):  # Requires five eligible results for each requested user.
    assert len(rows) == 5, f"User {user_id} has fewer than five eligible restaurants."  # Enforces the required list size.
    return rows  # Returns the verified recommendations.


def add_recommendation_ranks(rows):  # Adds the display rank to every recommendation.
    return [{"rank": index + 1, **row} for index, row in enumerate(rows)]  # Returns the five ordered rows.


def recommend_for_target_users(interactions):  # Refits on all ratings and creates the requested final lists.
    full_model = fit_item_model(interactions)  # Relearns user means and similarities from every available rating.
    recommendations = {user: recommend_for_user(full_model, interactions, user) for user in TARGET_USERS}  # Excludes all ratings from each user's list.
    return full_model, recommendations  # Returns the full-data model and final recommendations.


def run_restaurant_recommender():  # Runs sparsity, held-out evaluation, and full-data recommendations.
    interactions = load_interactions()  # Reads and validates the interaction data.
    sparsity = calculate_sparsity(interactions)  # Measures observed and possible user-restaurant pairs.
    holdout = evaluate_holdout(interactions)  # Evaluates both methods on the same random holdout.
    full_model, recommendations = recommend_for_target_users(interactions)  # Refits on all ratings and creates final lists.
    return {"interactions": interactions, "sparsity": sparsity, "rmse": holdout[2], "train_rating_count": len(holdout[0]), "test_rating_count": len(holdout[1]), "recommendations": recommendations, "full_model": full_model}  # Returns actual results to the report generator.
