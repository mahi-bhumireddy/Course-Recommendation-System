import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import mean_squared_error
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler


class CourseRecommender:
    def __init__(self, df, user_item_train=None, train_df=None, test_df=None):
        self.df = df
        self.user_item_train = user_item_train
        self.train_df = train_df
        self.test_df = test_df
        self.all_courses = (
            user_item_train.columns.tolist()
            if user_item_train is not None
            else sorted(df['course_name'].unique())
        )

        self._fit_popularity()
        self._fit_content()
        if self.user_item_train is not None:
            self._fit_collaborative()

    def _fit_popularity(self):
        course_stats = self.df.groupby('course_name', as_index=False).agg(
            avg_rating=('rating', 'mean'),
            total_enrollments=('enrollment_numbers', 'sum'),
            avg_feedback=('feedback_score', 'mean')
        )
        scaler = MinMaxScaler()
        course_stats[['norm_rating', 'norm_enroll']] = scaler.fit_transform(
            course_stats[['avg_rating', 'total_enrollments']]
        )
        course_stats['popularity_score'] = (
            0.7 * course_stats['norm_rating'] + 0.3 * course_stats['norm_enroll']
        )
        self.course_stats = course_stats

    def _fit_content(self):
        agg_dict = {'rating': 'mean'}
        potential_num_cols = [
            'difficulty_num', 'course_duration_hours',
            'course_price', 'cert_num', 'material_num'
        ]
        num_cols = [c for c in potential_num_cols if c in self.df.columns]
        for col in num_cols:
            agg_dict[col] = 'mean'

        course_profiles = (
            self.df.groupby('course_name', as_index=False)
            .agg(agg_dict)
            .sort_values('course_name')
            .reset_index(drop=True)
        )

        tfidf = TfidfVectorizer(stop_words='english')
        tfidf_mat = tfidf.fit_transform(course_profiles['course_name']).toarray()

        if num_cols:
            num_mat = MinMaxScaler().fit_transform(course_profiles[num_cols])
            content_features = np.hstack([tfidf_mat, num_mat])
        else:
            content_features = tfidf_mat

        self.content_sim_matrix = pd.DataFrame(
            cosine_similarity(content_features),
            index=course_profiles['course_name'],
            columns=course_profiles['course_name']
        )

    def _fit_collaborative(self):
        # Item-CF similarity
        self.item_sim_matrix = pd.DataFrame(
            cosine_similarity(self.user_item_train.T),
            index=self.all_courses,
            columns=self.all_courses
        )

        # Matrix Factorization (SVD)
        mat_vals = self.user_item_train.values
        user_means = np.true_divide(mat_vals.sum(1), (mat_vals != 0).sum(1) + 1e-9)
        mat_demeaned = np.where(mat_vals != 0, mat_vals - user_means.reshape(-1, 1), 0)

        n_comp = min(10, mat_demeaned.shape[1] - 1)
        svd = TruncatedSVD(n_components=n_comp, random_state=42)
        user_factors = svd.fit_transform(mat_demeaned)
        svd_preds = np.dot(user_factors, svd.components_) + user_means.reshape(-1, 1)
        self.svd_preds_df = pd.DataFrame(
            svd_preds, index=self.user_item_train.index, columns=self.all_courses
        )

    # Popularity-Based Recommendation
    def recommend_popularity(self, top_n=5):
        return self.course_stats.sort_values('popularity_score', ascending=False)[
            ['course_name', 'avg_rating', 'total_enrollments', 'popularity_score']
        ].head(top_n)

    # Content-Based Recommendation
    def recommend_content_based(self, user_id, top_n=5):
        if self.user_item_train is None or user_id not in self.user_item_train.index:
            return self.recommend_popularity(top_n)['course_name'].tolist()
        user_ratings = self.user_item_train.loc[user_id]
        taken = user_ratings[user_ratings > 0]
        if taken.empty:
            return self.recommend_popularity(top_n)['course_name'].tolist()

        scores = self.content_sim_matrix[taken.index].dot(taken) / (
            self.content_sim_matrix[taken.index].sum(axis=1) + 1e-9
        )
        unseen = scores[user_ratings == 0]
        return unseen.nlargest(top_n).index.tolist()

    # User-Based Collaborative Filtering
    def recommend_user_cf(self, user_id, top_k_users=25, top_n=5):
        if self.user_item_train is None or user_id not in self.user_item_train.index:
            return self.recommend_popularity(top_n)['course_name'].tolist()
        target_vec = self.user_item_train.loc[[user_id]]
        sims = cosine_similarity(target_vec, self.user_item_train)[0]
        sim_series = pd.Series(sims, index=self.user_item_train.index).drop(user_id)
        top_users = sim_series.nlargest(top_k_users)

        neighbor_ratings = self.user_item_train.loc[top_users.index]
        scores = neighbor_ratings.T.dot(top_users) / (top_users.sum() + 1e-9)
        unseen = scores[self.user_item_train.loc[user_id] == 0]
        return unseen.nlargest(top_n).index.tolist()

    def predict_item_cf_scores(self, user_id):
        user_ratings = self.user_item_train.loc[user_id]
        taken = user_ratings[user_ratings > 0]
        if taken.empty:
            return pd.Series(self.df['rating'].mean(), index=self.all_courses)
        return self.item_sim_matrix[taken.index].dot(taken) / (
            self.item_sim_matrix[taken.index].sum(axis=1) + 1e-9
        )

    
    # Item-Based Collaborative Filtering
    def recommend_item_cf(self, user_id, top_n=5):
        if self.user_item_train is None or user_id not in self.user_item_train.index:
            return self.recommend_popularity(top_n)['course_name'].tolist()
        scores = self.predict_item_cf_scores(user_id)
        unseen = scores[self.user_item_train.loc[user_id] == 0]
        return unseen.nlargest(top_n).index.tolist()

    
    # Singular Value Decomposition
    def recommend_svd(self, user_id, top_n=5):
        if self.user_item_train is None or user_id not in self.svd_preds_df.index:
            return self.recommend_popularity(top_n)['course_name'].tolist()
        unseen = self.svd_preds_df.loc[user_id][self.user_item_train.loc[user_id] == 0]
        return unseen.nlargest(top_n).index.tolist()

    
    # Hybrid Recommendation
    def hybrid_recommender(self, user_id, top_n=5, alpha=0.6):
        if (
            self.user_item_train is None
            or user_id not in self.user_item_train.index
            or (self.user_item_train.loc[user_id] > 0).sum() == 0
        ):
            return self.recommend_popularity(top_n)['course_name'].tolist()

        user_ratings = self.user_item_train.loc[user_id]
        taken = user_ratings[user_ratings > 0]

        c_scores = self.content_sim_matrix[taken.index].dot(taken) / (
            self.content_sim_matrix[taken.index].sum(axis=1) + 1e-9
        )
        c_norm = (c_scores - c_scores.min()) / (c_scores.max() - c_scores.min() + 1e-9)

        s_scores = self.svd_preds_df.loc[user_id]
        s_norm = (s_scores - s_scores.min()) / (s_scores.max() - s_scores.min() + 1e-9)

        hybrid_scores = alpha * s_norm + (1 - alpha) * c_norm
        unseen = hybrid_scores[user_ratings == 0]
        return unseen.nlargest(top_n).index.tolist()

    # Evaluation
    def evaluate(self, train_df=None, test_df=None, k=5, n_sample_users=500, rating_threshold=3.5):
        train_data = train_df if train_df is not None else self.train_df
        test_data = test_df if test_df is not None else self.test_df

        if self.user_item_train is None or train_data is None or test_data is None:
            raise ValueError("user_item_train, train_df, and test_df are required for evaluation.")

        valid_test = test_data[test_data['user_id'].isin(self.user_item_train.index)].copy()
        global_mean = train_data['rating'].mean()

        svd_test_preds = [
            self.svd_preds_df.at[u, c]
            for u, c in zip(valid_test['user_id'], valid_test['course_name'])
        ]
        baseline_preds = [global_mean] * len(valid_test)

        sample_users = valid_test['user_id'].unique()[:n_sample_users]
        relevant_by_user = (
            valid_test[valid_test['rating'] >= rating_threshold]
            .groupby('user_id')['course_name']
            .apply(set)
            .to_dict()
        )

        def precision_at_k(rec_fn):
            hits = []
            for u in sample_users:
                rel = relevant_by_user.get(u, set())
                if not rel:
                    continue
                recs = set(rec_fn(u, top_n=k))
                hits.append(len(recs & rel) / k)
            return float(np.mean(hits)) if hits else 0.0

        results_summary = pd.DataFrame({
            'Model': [
                '1. Popularity Baseline',
                '2. Content-Based',
                '3. User-Based CF',
                '4. Item-Based CF',
                '5. Matrix Factorization (SVD)',
                '6. Hybrid (SVD + Content)'
            ],
            f'Precision@{k}': [
                round(precision_at_k(lambda u, top_n=k: self.recommend_popularity(top_n)['course_name'].tolist()), 4),
                round(precision_at_k(self.recommend_content_based), 4),
                round(precision_at_k(self.recommend_user_cf), 4),
                round(precision_at_k(self.recommend_item_cf), 4),
                round(precision_at_k(self.recommend_svd), 4),
                round(precision_at_k(self.hybrid_recommender), 4)
            ]
        })

        rmse_metrics = {
            'baseline_rmse': round(float(np.sqrt(mean_squared_error(valid_test['rating'], baseline_preds))), 4),
            'svd_rmse': round(float(np.sqrt(mean_squared_error(valid_test['rating'], svd_test_preds))), 4)
        }

        return results_summary, rmse_metrics


# --- Standalone wrapper functions ---

def recommend_popularity(df, top_n=5):
    return CourseRecommender(df).recommend_popularity(top_n=top_n)

def recommend_content_based(df, user_item_train, user_id, top_n=5):
    return CourseRecommender(df, user_item_train).recommend_content_based(user_id, top_n=top_n)

def recommend_user_cf(df, user_item_train, user_id, top_k_users=25, top_n=5):
    return CourseRecommender(df, user_item_train).recommend_user_cf(user_id, top_k_users=top_k_users, top_n=top_n)

def recommend_item_cf(df, user_item_train, user_id, top_n=5):
    return CourseRecommender(df, user_item_train).recommend_item_cf(user_id, top_n=top_n)

def recommend_svd(df, user_item_train, user_id, top_n=5):
    return CourseRecommender(df, user_item_train).recommend_svd(user_id, top_n=top_n)

def hybrid_recommender(df, user_item_train, user_id, top_n=5, alpha=0.6):
    return CourseRecommender(df, user_item_train).hybrid_recommender(user_id, top_n=top_n, alpha=alpha)

def evaluate_models(df, user_item_train, train_df, test_df, k=5, n_sample_users=500):
    rec = CourseRecommender(df, user_item_train, train_df, test_df)
    return rec.evaluate(k=k, n_sample_users=n_sample_users)