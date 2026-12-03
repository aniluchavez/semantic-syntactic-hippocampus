%% Decimation Scaling Analyses (RSA + Likelihood Encoding)
%% Xinyuan Yan
%% - RSA scaling: rho(RDM_GPT, RDM_HIP_subN) vs N neurons
%% - Encoding scaling: CV log-likelihood improvement (DeltaLL) vs N neurons
%% Uses your exact loading + noun cleaning pipeline (token-level, no averaging)

clear all; close all;

%% ===================== USER PARAMETERS =====================
rng(1);


% RSA scaling
do_RSA_scaling = true;
rsa_pair_samples = 60000;    % number of (i<j) pairs subsampled for RSA correlation
rsa_dist = 'cosine';         % distance for RDMs
rsa_n_repeats = 200;         % # random neuron subsets per N
rsa_neuron_sizes = [5 10 20 40 80 160 320 498]; % adjust last to your max neurons

% Encoding scaling (likelihood)
do_LL_scaling = true;
Kfold = 5;
nPC = 100;                  % GPT PCs

ll_n_repeats = 100;          % # random neuron subsets per N
ll_neuron_sizes = [5 10 20 40 80 160 320 498]; % adjust
use_fixed_lambda = false;    % if true: use lambda_fixed below
lambda_fixed = 1e3;

% Controls
do_shuffle_control = true;   % shuffle mapping between X and y for null (stronger than intercept-only)
n_shuffle = 50;              % repeats for shuffle curve per N (set 0 to skip)

% Output
outdir = 'decimation_results_gpt2large_layer_0';
if ~exist(outdir,'dir'), mkdir(outdir); end

%% ===================== LOAD DATA (YOUR PIPELINE) =====================
datapath = pwd;
cd ..
rootpath = pwd;
cd(datapath);

load([rootpath, filesep, 'hpc_rates498.mat']);   % provides 'rates' [words x neurons]
wordsFR = rates;
n_neurons = size(wordsFR, 2);
csvPath = [rootpath,filesep,'npy_csv'];

n_neurons_total = size(wordsFR,2);


% Read everything; keep original header names like dim_0, dim_1, ...
csvFile = 'word_semantic_layer0.csv';
T = readtable([csvPath,filesep,csvFile], 'VariableNamingRule', 'preserve');
wordsmMERT= table2array(T(:, 2:end)); % [words x 1280]


%% ===================== DROP WORDS WITH ANY NaN (GLOBAL) =====================
goodWords = ~any(isnan(wordsFR), 2) & ~any(isnan(wordsmMERT), 2);   % keep words finite in BOTH
nDropped  = sum(~goodWords);
wordsFR   = wordsFR(goodWords, :);                % keep FR and embeddings row-aligned
wordsmMERT = wordsmMERT(goodWords, :);
n_words   = size(wordsmMERT, 1);
fprintf('Dropped %d words with NaN FR; %d words retained for all neurons.\n', nDropped, n_words);




%% ===================== PRECOMPUTE GPT PCs FOR ENCODING =====================
% Standardize GPT embeddings across words
Xfull = zscore(wordsmMERT);  % [words x 1280]

% PCA
[coeff, score, ~, ~, explained] = pca(Xfull, 'Centered', false);
Xpc = score(:, 1:nPC);           % [words x nPC]
expl100 = sum(explained(1:nPC));
fprintf('GPT PCA: %d PCs explain %.2f%% variance\n', nPC, expl100);
n_words  =  size(wordsmMERT,1);
% Add intercept for ridge regressions
Xpc_i = [ones(n_words,1), Xpc];  % [words x (1+nPC)]

%% ===================== PRECOMPUTE RSA WORD-PAIR SAMPLES =====================
% We will sample pairs (i<j) once and reuse; for each neuron subset compute distances on these pairs only.
if do_RSA_scaling
    fprintf('\nPreparing RSA pair subsample...\n');
    % Precompute GPT distances on sampled pairs
    % Create random pair indices (i<j)
    max_pairs = n_words*(n_words-1)/2;
    m = min(rsa_pair_samples, max_pairs);
    [pair_i, pair_j] = sample_pairs_upper(n_words, m);  % helper below

    % GPT distance vector on these pairs
    dGPT = pairwise_distance_rows(wordsmMERT, pair_i, pair_j, rsa_dist);
    fprintf('RSA: sampled %d pairs (out of %d total)\n', m, max_pairs);
end

%% ===================== RSA SCALING =====================
RSA = struct();
if do_RSA_scaling
    rsa_sizes = unique(min(rsa_neuron_sizes, n_neurons_total));
    rsa_sizes = rsa_sizes(rsa_sizes>=1);
    RSA.sizes = rsa_sizes;
    RSA.rho_mean = nan(size(rsa_sizes));
    RSA.rho_ci95 = nan(numel(rsa_sizes), 2);
    RSA.rho_dist = cell(size(rsa_sizes));

    fprintf('\nRunning RSA scaling...\n');
    for si = 1:numel(rsa_sizes)
        N = rsa_sizes(si);
        rho_rep = nan(rsa_n_repeats,1);

        for r = 1:rsa_n_repeats
            idxN = randperm(n_neurons_total, N);
            FRsub = wordsFR(:, idxN);

            % HIP distances on sampled pairs
            dHIP = pairwise_distance_rows(FRsub, pair_i, pair_j, rsa_dist);

            % Spearman rho for the distance vectors
            rho_rep(r) = corr(dGPT(:), dHIP(:), 'Type', 'Spearman', 'Rows','complete');
        end

        RSA.rho_dist{si} = rho_rep;
        RSA.rho_mean(si) = mean(rho_rep, 'omitnan');
        RSA.rho_ci95(si,:) = prctile(rho_rep, [2.5 97.5]);

        fprintf('RSA N=%d: rho=%.4f (95%% CI [%.4f %.4f])\n', ...
            N, RSA.rho_mean(si), RSA.rho_ci95(si,1), RSA.rho_ci95(si,2));
    end

    % Shuffle control for RSA: permute word order for HIP (break mapping), keep GPT fixed
    if do_shuffle_control && n_shuffle>0
        RSA.shuffle_mean = nan(size(rsa_sizes));
        RSA.shuffle_ci95 = nan(numel(rsa_sizes), 2);

        fprintf('\nRunning RSA shuffle control...\n');
        for si = 1:numel(rsa_sizes)
            N = rsa_sizes(si);
            rho_sh = nan(n_shuffle,1);
            for s = 1:n_shuffle
                idxN = randperm(n_neurons_total, N);
                FRsub = wordsFR(:, idxN);

                permW = randperm(n_words);
                FRsub_perm = FRsub(permW, :);

                dHIP_sh = pairwise_distance_rows(FRsub_perm, pair_i, pair_j, rsa_dist);
                rho_sh(s) = corr(dGPT(:), dHIP_sh(:), 'Type','Spearman','Rows','complete');
            end
            RSA.shuffle_mean(si) = mean(rho_sh,'omitnan');
            RSA.shuffle_ci95(si,:) = prctile(rho_sh,[2.5 97.5]);

            fprintf('RSA shuffle N=%d: rho=%.4f\n', N, RSA.shuffle_mean(si));
        end
    end

    % Plot RSA scaling
    fig = figure('Color','w','Position',[100 100 650 450]);
    hold on;
    errorbar(RSA.sizes, RSA.rho_mean, ...
        RSA.rho_mean - RSA.rho_ci95(:,1), RSA.rho_ci95(:,2) - RSA.rho_mean, 'k.-', ...
        'LineWidth', 1.5, 'MarkerSize', 18);

    if isfield(RSA,'shuffle_mean')
        errorbar(RSA.sizes, RSA.shuffle_mean, ...
            RSA.shuffle_mean - RSA.shuffle_ci95(:,1), RSA.shuffle_ci95(:,2) - RSA.shuffle_mean, ...
            'k--', 'LineWidth', 1.2);
        legend({'RSA (mean ±95% CI)','Shuffle control'}, 'Location','southeast');
    else
        legend({'RSA (mean ±95% CI)'}, 'Location','southeast');
    end

    xlabel('# neurons in subset');
    ylabel('Spearman \rho (GPT RDM vs HIP RDM)');
    title(sprintf('RSA decimation scaling (pairs=%d, repeats=%d)', ...
        min(rsa_pair_samples, max_pairs), rsa_n_repeats));
    set(gca,'FontSize',12);
    grid on;

    print(fig, fullfile(outdir,'RSA_decimation_scaling.pdf'), '-dpdf','-bestfit','-r300');
    saveas(fig, fullfile(outdir,'RSA_decimation_scaling.png'));
end

%% ===================== SAVE =====================
save(fullfile(outdir,'decimation_scaling_results_semantic.mat'), '-v7.3');

%% ===================== HELPER FUNCTIONS =====================
function [pi, pj] = sample_pairs_upper(n, m)
% Sample m unique pairs (i<j) approximately uniformly without constructing all pairs.
% Strategy: sample (i,j) with i<j and accept until m unique.
% For large n, collisions are rare when m << n(n-1)/2.
    pi = zeros(m,1); pj = zeros(m,1);
    seen = containers.Map('KeyType','char','ValueType','logical');
    k = 0;
    while k < m
        i = randi(n-1);
        j = randi([i+1, n]);
        key = sprintf('%d_%d', i, j);
        if ~isKey(seen, key)
            k = k + 1;
            pi(k) = i; pj(k) = j;
            seen(key) = true;
        end
    end
end

function d = pairwise_distance_rows(A, pi, pj, disttype)
% Compute distance between rows A(pi,:) and A(pj,:) for many pairs.
% Supports 'cosine' and 'euclidean'.
    Ai = A(pi, :);
    Aj = A(pj, :);
    switch lower(disttype)
        case 'cosine'
            % cosine distance = 1 - cosine similarity
            num = sum(Ai .* Aj, 2);
            den = sqrt(sum(Ai.^2,2)) .* sqrt(sum(Aj.^2,2)) + eps;
            d = 1 - (num ./ den);
        case 'euclidean'
            d = sqrt(sum((Ai - Aj).^2, 2));
        otherwise
            error('Unsupported disttype: %s', disttype);
    end
end

function lambda_best = choose_lambda_by_cv_LL(X, Y, cvp, lambda_grid)
% Choose lambda that maximizes total CV log-likelihood (Gaussian) across neurons
% under ridge regression. Uses the same folds as outer CV.
    K = cvp.NumTestSets;
    ll_by_lambda = zeros(numel(lambda_grid),1);

    for li = 1:numel(lambda_grid)
        lam = lambda_grid(li);
        ll_total = 0;

        for k = 1:K
            tr = training(cvp,k);
            te = test(cvp,k);

            Xtr = X(tr,:); Xte = X(te,:);
            Ytr = Y(tr,:); Yte = Y(te,:);

            B = ridge_closed_form(Xtr, Ytr, lam);     % [p x N]
            Yhat = Xte * B;

            % Gaussian log-likelihood with sigma^2 estimated from training residuals per neuron
            Res_tr = Ytr - Xtr*B;
            sig2 = var(Res_tr, 0, 1) + 1e-8;          % [1 x N]
            ll_total = ll_total + gaussian_ll(Yte, Yhat, sig2);
        end

        ll_by_lambda(li) = ll_total;
    end

    [~, idx] = max(ll_by_lambda);
    lambda_best = lambda_grid(idx);
end

function deltaLL = cv_deltaLL_gaussian_ridge(X, Y, cvp, lambda)
% Cross-validated Delta log-likelihood: (model - intercept-only null)
% Summed across neurons and across test observations.
    K = cvp.NumTestSets;
    deltaLL = 0;

    for k = 1:K
        tr = training(cvp,k);
        te = test(cvp,k);

        Xtr = X(tr,:); Xte = X(te,:);
        Ytr = Y(tr,:); Yte = Y(te,:);

        % Ridge model
        B = ridge_closed_form(Xtr, Ytr, lambda);
        Yhat = Xte * B;

        % Null model: intercept-only (mean of training)
        mu = mean(Ytr, 1);           % [1 x N]
        Ynull = repmat(mu, sum(te), 1);

        % sigma^2 estimated from training residuals (for each model separately)
        Res_tr = Ytr - Xtr*B;
        sig2_m = var(Res_tr, 0, 1) + 1e-8;

        Res0_tr = Ytr - repmat(mu, sum(tr), 1);
        sig2_0 = var(Res0_tr, 0, 1) + 1e-8;

        ll_m = gaussian_ll(Yte, Yhat, sig2_m);
        ll_0 = gaussian_ll(Yte, Ynull, sig2_0);

        deltaLL = deltaLL + (ll_m - ll_0);
    end
end

function B = ridge_closed_form(X, Y, lambda)
% Closed-form ridge for multi-output:
% B = (X'X + lambda*I)^(-1) X'Y, but do not penalize intercept column
    p = size(X,2);
    I = eye(p);
    I(1,1) = 0;   % do not regularize intercept
    B = (X'*X + lambda*I) \ (X'*Y);
end

function ll = gaussian_ll(Y, Yhat, sig2)
% Gaussian log-likelihood summed over all entries:
% ll = sum_{t,n} [ -0.5*log(2*pi*sig2_n) - (y-ŷ)^2/(2*sig2_n) ]
    T = size(Y,1);
    sig2 = reshape(sig2, 1, []);                 % [1 x N]
    term1 = -0.5 * T * sum(log(2*pi*sig2));
    term2 = -0.5 * sum(sum((Y - Yhat).^2 ./ sig2));
    ll = term1 + term2;
end