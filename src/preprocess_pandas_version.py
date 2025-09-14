import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
import warnings
import os

warnings.filterwarnings('ignore')

def create_sequence_features(df):
    """시퀀스 관련 피처를 생성합니다."""
    print("Creating sequence features...")
    # seq가 문자열이 아닌 경우를 대비하여 .astype(str) 추가
    df['seq_items'] = df['seq'].astype(str).str.split(',')
    df['seq_length'] = df['seq_items'].str.len()
    df['unique_items'] = df['seq_items'].apply(lambda x: len(set(x)))
    df['diversity_ratio'] = df['unique_items'] / df['seq_length']
    df.drop(columns=['seq_items'], inplace=True)
    return df

def create_advanced_features(train_df, test_df):
    """PCA 및 클러스터링 기반의 고급 피처를 생성합니다."""
    print("Creating advanced features (PCA, Clustering)...")
    
    # PCA와 클러스터링에 사용할 수치형 피처 선택
    # 'clicked', 'seq' 등 비수치형 및 타겟 변수 제외
    numeric_cols = train_df.select_dtypes(include=np.number).columns.tolist()
    features_to_exclude = ['clicked', 'user_id'] # user_id가 있다면 제외
    numeric_cols = [col for col in numeric_cols if col not in features_to_exclude]
    
    print(f"Number of numeric features for PCA/Clustering: {len(numeric_cols)}")

    # 1. 데이터 스케일링 및 결측값 처리
    # 테스트 데이터에 동일한 변환을 적용하기 위해 훈련 데이터에서 fit
    scaler = StandardScaler()
    
    # 훈련 데이터
    train_numeric_data = train_df[numeric_cols].fillna(train_df[numeric_cols].median())
    train_scaled = scaler.fit_transform(train_numeric_data)
    
    # 테스트 데이터
    test_numeric_data = test_df[numeric_cols].fillna(train_df[numeric_cols].median()) # 훈련 데이터의 중앙값으로 채움
    test_scaled = scaler.transform(test_numeric_data)

    # 2. PCA 피처 생성
    pca = PCA(n_components=5, random_state=42)
    train_pca = pca.fit_transform(train_scaled)
    test_pca = pca.transform(test_scaled)
    
    for i in range(train_pca.shape[1]):
        train_df[f'PC{i+1}'] = train_pca[:, i]
        test_df[f'PC{i+1}'] = test_pca[:, i]
        
    print("PCA features created.")

    # 3. 클러스터링 피처 생성
    kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
    train_df['cluster_id'] = kmeans.fit_predict(train_scaled)
    test_df['cluster_id'] = kmeans.predict(test_scaled)
    
    print("Clustering features created.")
    
    return train_df, test_df

def main():
    """메인 전처리 함수"""
    print("Starting data preprocessing...")
    
    # 데이터 경로 설정
    data_dir = 'data'
    train_path = os.path.join(data_dir, 'train.parquet')
    test_path = os.path.join(data_dir, 'test.parquet')
    
    # 데이터 로드
    try:
        train_df = pd.read_parquet(train_path)
        test_df = pd.read_parquet(test_path)
        print("Data loaded successfully from .parquet files.")
    except Exception as e:
        print(f"Error loading parquet files: {e}")
        print("Please ensure 'train.parquet' and 'test.parquet' exist in the 'data' directory.")
        return

    # 1. 시퀀스 피처 생성
    train_df = create_sequence_features(train_df)
    test_df = create_sequence_features(test_df)
    
    # 2. 고급 피처 생성 (PCA, 클러스터링)
    # seq 컬럼은 더 이상 필요 없으므로 PCA/클러스터링 전에 제외
    train_df_no_seq = train_df.drop(columns=['seq'])
    test_df_no_seq = test_df.drop(columns=['seq'])
    
    train_processed, test_processed = create_advanced_features(train_df_no_seq, test_df_no_seq)
    
    # 3. 처리된 데이터 저장
    output_train_path = os.path.join(data_dir, 'train_processed.parquet')
    output_test_path = os.path.join(data_dir, 'test_processed.parquet')
    
    train_processed.to_parquet(output_train_path, index=False)
    test_processed.to_parquet(output_test_path, index=False)
    
    print("Preprocessing complete.")
    print(f"Processed training data saved to: {output_train_path}")
    print(f"Processed test data saved to: {output_test_path}")
    print("\nNew features added:")
    new_features = ['seq_length', 'unique_items', 'diversity_ratio'] + [f'PC{i+1}' for i in range(5)] + ['cluster_id']
    print(new_features)
    print("\nSample of processed training data:")
    print(train_processed.head())

if __name__ == '__main__':
    main()
