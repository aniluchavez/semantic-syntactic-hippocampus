%% Per-Neuron Semantic Encoding Test (Ridge + Permutation Significance)
%% Xinyuan Yan
%% For each neuron: fit a ridge encoding model (semantic embedding PCs -> firing rate)
%% with k-fold CV + best-lambda search, then test the cross-validated log-likelihood
%% against a shuffled-label null. A neuron "encodes semantics" if permutation p < 0.05.
%%
%% NaN handling: any word with a NaN firing rate in ANY neuron is dropped up front,
%% so all neurons share the same word set (and the same design matrix / folds).
%%
%% Lambda + null: observed statistic is the best-lambda CV log-likelihood; on every
%% permutation the null statistic also maxes over the same lambda grid, so the lambda
%% search cannot inflate significance.

clear all; close all;
rng(1);

%% ===================== USER PARAMETERS =====================
Kfold       = 5;
nPC         = 100;
lambda_grid = logspace(-3, 5, 15);
use_fixed_lambda = false;
lambda_fixed     = 1e3;

n_perm = 500;
alpha  = 0.05;

outdir = 'semantic_encoding_results_gpt2large_layer0';
if ~exist(outdir,'dir'), mkdir(outdir); end

%% ===================== LOAD DATA =====================


datapath = pwd;
cd ..
rootpath = pwd;
cd(datapath);

load([rootpath, filesep, 'hpc_rates498.mat']);   % provides 'rates' [words x neurons]
wordsFR = rates;
n_neurons = size(wordsFR, 2);
csvPath = [rootpath,filesep,'npy_csv'];

csvFile = 'word_semantic_layer0.csv';
T = readtable([csvPath,filesep,csvFile], 'VariableNamingRule', 'preserve');
wordsBERT = table2array(T(:, 2:end));             % [words x 1024]

%% ===================== DROP WORDS WITH ANY NaN (GLOBAL) =====================
goodWords = ~any(isnan(wordsFR), 2) & ~any(isnan(wordsBERT), 2);   % keep words finite in BOTH
nDropped  = sum(~goodWords);
wordsFR   = wordsFR(goodWords, :);                % keep FR and embeddings row-aligned
wordsBERT = wordsBERT(goodWords, :);
n_words   = size(wordsBERT, 1);
fprintf('Dropped %d words with NaN FR; %d words retained for all neurons.\n', nDropped, n_words);

%% ===================== DESIGN MATRIX (PCA on embeddings) =====================
Xfull = zscore(wordsBERT);
[~, score, ~, ~, explained] = pca(Xfull, 'Centered', false);
Xpc_i = [ones(n_words,1), score(:, 1:nPC)];       % intercept + nPC semantic PCs

cumvar = cumsum(explained);
fprintf('PCA: %d PCs explain %.2f%% of variance\n', nPC, cumvar(nPC));

if use_fixed_lambda, lambdas = lambda_fixed; else, lambdas = lambda_grid; end
nLam = numel(lambdas);

%% ===================== PRECOMPUTE FOLDS + RIDGE OPERATORS =====================
cvp = cvpartition(n_words, 'KFold', Kfold);
[foldTr, foldTe, Xtr_c, Xte_c, W_c] = build_ridge_ops(Xpc_i, cvp, lambdas);

%% ===================== OBSERVED STATISTIC (best-lambda CV LL per neuron) =====================
cvLL_obs = cv_loglik_all(wordsFR, foldTr, foldTe, Xtr_c, Xte_c, W_c);  % [nLam x n_neurons]
[obsStat, bestLamIdx] = max(cvLL_obs, [], 1);                          % [1 x n_neurons]
bestLambda = lambdas(bestLamIdx);

%% ===================== BETA COEFFICIENTS AT BEST LAMBDA =====================
% refit ridge on ALL words at each neuron's selected lambda -> final encoding weights.
% beta is in PC space: row 1 = intercept, rows 2:end = weights on the nPC semantic PCs.
p   = size(Xpc_i, 2);
I0  = eye(p); I0(1,1) = 0;                 % intercept unpenalized (same as CV)
XtX = Xpc_i' * Xpc_i;
XtY = Xpc_i' * wordsFR;                    % [p x n_neurons]

Beta = zeros(p, n_neurons);
for lv = unique(bestLambda)                % group neurons sharing a lambda -> one solve each
    sel = (bestLambda == lv);
    Beta(:, sel) = (XtX + lv*I0) \ XtY(:, sel);
end

intercepts = Beta(1, :);                   % [1 x n_neurons]
Beta_pc    = Beta(2:end, :);               % [nPC x n_neurons]  weights on semantic PCs



cvLL_intercept = cv_loglik_intercept(wordsFR, foldTr, foldTe);         % intercept-only LL
deltaLL_obs = obsStat - cvLL_intercept;                               % effect size

%% ===================== PERMUTATION NULL =====================
geCount  = zeros(1, n_neurons);
nullStat = zeros(n_perm, n_neurons);
delete(gcp('nocreate'));
parpool(32);

parfor s = 1:n_perm
    permW = randperm(n_words);
    Yperm = wordsFR(permW, :);
    ns = max(cv_loglik_all(Yperm, foldTr, foldTe, Xtr_c, Xte_c, W_c), [], 1);
    nullStat(s,:) = ns;
    geCount = geCount + (ns >= obsStat);
    fprintf('  perm %d done\n', s);     % prints as each worker finishes
end


pval   = (1 + geCount) ./ (n_perm + 1);
is_sig = pval < alpha;
nSig   = sum(is_sig);

delete(gcp('nocreate'));


%% ===================== RESULT =====================
fprintf('Semantic encoding (p < %.2f): %d / %d = %.1f%%\n', ...
        alpha, nSig, n_neurons, 100*nSig/n_neurons);

%% ===================== FIGURES =====================
fig1 = figure('Color','w','Position',[100 100 560 420]);
histogram(pval, 0:0.025:1, 'FaceColor',[0.4 0.55 0.85]); hold on;
xline(alpha, 'r--', 'LineWidth', 1.5);
xlabel('permutation p-value'); ylabel('# neurons');
title(sprintf('%d/%d (%.1f%%) neurons encode semantics  (p < %.2f)', ...
    nSig, n_neurons, 100*nSig/n_neurons, alpha));
set(gca,'FontSize',12); box off;
print(fig1, fullfile(outdir,'pvalue_histogram.pdf'), '-dpdf','-bestfit','-r300');
saveas(fig1, fullfile(outdir,'pvalue_histogram.png'));

fig2 = figure('Color','w','Position',[100 100 420 420]);
pie([nSig, n_neurons-nSig]);
colormap([0.40 0.55 0.85; 0.80 0.80 0.80]);
legend({sprintf('encodes (%d)',nSig), sprintf('n.s. (%d)',n_neurons-nSig)}, ...
       'Location','southoutside');
title(sprintf('Semantic encoding  n = %d/%d', nSig, n_neurons));
print(fig2, fullfile(outdir,'significant_pie.pdf'), '-dpdf','-bestfit','-r300');
saveas(fig2, fullfile(outdir,'significant_pie.png'));

%% ===================== SAVE =====================
save(fullfile(outdir,'semantic_encoding_permutation_results.mat'), ...
    'pval','is_sig','obsStat','nullStat','deltaLL_obs','bestLambda', ...
    'cvLL_obs','cvLL_intercept','nSig','n_neurons','alpha','n_perm', ...
    'lambdas','nPC','goodWords','nDropped','Beta_pc','-v7.3');

%% ===================== HELPER FUNCTIONS =====================
function [foldTr, foldTe, Xtr_c, Xte_c, W_c] = build_ridge_ops(X, cvp, lambdas)
% Precompute fold blocks and ridge operators W = (X'X + lambda*I)^-1 X' (intercept unpenalized).
    Kfold = cvp.NumTestSets;  nLam = numel(lambdas);  p = size(X,2);
    foldTr = cell(Kfold,1);  foldTe = cell(Kfold,1);
    Xtr_c  = cell(Kfold,1);  Xte_c  = cell(Kfold,1);  W_c = cell(Kfold,nLam);
    I0 = eye(p); I0(1,1) = 0;
    for k = 1:Kfold
        tr = training(cvp,k);  te = test(cvp,k);
        foldTr{k} = tr;  foldTe{k} = te;
        Xtr = X(tr,:);   Xte = X(te,:);
        Xtr_c{k} = Xtr;  Xte_c{k} = Xte;
        XtX = Xtr' * Xtr;
        for li = 1:nLam
            W_c{k,li} = (XtX + lambdas(li)*I0) \ Xtr';
        end
    end
end

function cvLL = cv_loglik_all(Y, foldTr, foldTe, Xtr_c, Xte_c, W_c)
% Cross-validated Gaussian log-likelihood per neuron, every lambda. Returns [nLam x N].
% sigma^2 estimated from TRAINING residuals (out-of-sample LL).
    Kfold = numel(foldTr);  nLam = size(W_c,2);  N = size(Y,2);
    cvLL = zeros(nLam, N);
    for k = 1:Kfold
        tr = foldTr{k}; te = foldTe{k};
        Ytr = Y(tr,:);  Yte = Y(te,:);
        Xtr = Xtr_c{k}; Xte = Xte_c{k};
        for li = 1:nLam
            B    = W_c{k,li} * Ytr;
            Yhat = Xte * B;
            Rtr  = Ytr - Xtr * B;
            sig2 = var(Rtr, 0, 1) + 1e-8;
            cvLL(li,:) = cvLL(li,:) + gaussian_ll_perneuron(Yte, Yhat, sig2);
        end
    end
end

function ll = cv_loglik_intercept(Y, foldTr, foldTe)
% CV Gaussian log-likelihood per neuron for the intercept-only model. Returns [1 x N].
    Kfold = numel(foldTr);  N = size(Y,2);  ll = zeros(1,N);
    for k = 1:Kfold
        tr = foldTr{k}; te = foldTe{k};
        Ytr = Y(tr,:);  Yte = Y(te,:);
        mu   = mean(Ytr, 1);
        Yhat = repmat(mu, size(Yte,1), 1);
        Rtr  = Ytr - repmat(mu, size(Ytr,1), 1);
        sig2 = var(Rtr, 0, 1) + 1e-8;
        ll   = ll + gaussian_ll_perneuron(Yte, Yhat, sig2);
    end
end

function ll = gaussian_ll_perneuron(Y, Yhat, sig2)
% Per-neuron Gaussian log-likelihood summed over test rows. Y,Yhat: [T x N], sig2: [1 x N].
    T    = size(Y,1);
    sig2 = reshape(sig2, 1, []);
    ll   = -0.5*T*log(2*pi) - 0.5*T*log(sig2) - 0.5*sum((Y - Yhat).^2, 1) ./ sig2;
end

