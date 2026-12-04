
% FIGURE3_FROM_CSV  Reproduce Caucheteux et al. (2021), Figure 3, straight from
% the CSVs written by npz_to_csv.py.
%
%   Xbar (syntactic embedding, red)  = compositional_syntactic
%   X    (full activations,    grey) = compositional_syntactic + compositional_semantic
%                                      ( = X^(comp layer) )
%
%   Decodes semantic features (word freq, word vector) and syntactic features
%   (POS, tree depth) from Xbar vs X. Expected: syntactic decode from BOTH;
%   semantic decode from X but collapse toward 0 on Xbar.
%
%   Setup (Appendix C): 10-fold CV, ridge lambda by generalized cross-validation
%   over 10 log-spaced values in [1e-3,1e6]; R^2 for continuous, ADJUSTED balanced
%   accuracy (chance = 0) for categorical; semantic features on content words only.
%
%   Usage:
%     figure3_from_csv                                   % uses defaults below
%     figure3_from_csv('npz_csv','features.csv')
%     figure3_from_csv('npz_csv','features.csv','npz_csv/word_vectors.csv')
clear all; close all;
csvdir   = [pwd,filesep,'npy_csv']; 
featfile = [pwd,filesep,'features_noprunc.csv'];      % from my earlier deliverable
vecfile  = fullfile(csvdir,'Podcast_FastText_Embeddings.csv'); 

% ------------------------------------------------------------ load embeddings

Bs = readmatrix(fullfile(csvdir,'word_syntax.csv'));  % col1=rows, rest=Xbar
Cm = readmatrix(fullfile(csvdir,'word_semantic.csv'));   % col1=rows, rest=X-Xbar
X = readmatrix(fullfile(csvdir,'word_original.csv')); 

Xbar = Bs;
X    = X;         % full activations at the compositional layer
clear Bs Cm
fprintf('[load] Xbar %dx%d | X %dx%d | NaN rows (dropped sents)=%d\n', ...
        size(Xbar,1),size(Xbar,2),size(X,1),size(X,2), sum(any(isnan(Xbar),2)));

% ------------------------------------------------------------ load features
F = readtable(featfile);

pos        = string(F.pos);
tree_depth = double(F.tree_depth);
zipf_freq  = double(F.zipf_freq);
is_content = logical(F.is_content);

% ------------------------------------------------------------ optional vectors
has_vec = true;
if exist(vecfile,'file')
    wv = readmatrix(vecfile);wv = wv([2:end],[2:end]);
    if size(wv,1) == size(X,1)
        wordvec = wv; has_vec = true;
        fprintf('[info] loaded word vectors %dx%d from %s\n', size(wv,1), size(wv,2), vecfile);
    else
        warning('word_vectors.csv has %d rows but X has %d; skipping word-vector bar.', ...
                 size(wv,1), size(X,1));
    end
else
    fprintf('[info] no %s -> word-vector bar omitted (run make_word_vectors.py to add it).\n', vecfile);
end

% ------------------------------------------------------------ decoding problems
K       = 10;
lambdas = logspace(-3, 6, 10);
finE    = @(E) all(isfinite(E), 2);


% The three semantic features are only computed for verbs, nouns and adjectives 
% (as defined by Spacy part-of-speech tags)


feat = {};                                            % name, type, row-mask, target
feat(end+1,:) = {'POS',         'clf', true(size(pos)),  pos};
feat(end+1,:) = {'Tree depth',  'reg', true(size(pos)),  tree_depth};
feat(end+1,:) = {'Word freq',   'reg', is_content,       zipf_freq};
if has_vec
    feat(end+1,:) = {'Word vector','reg', is_content,     wordvec};
end


isSyn = [true true false false];

fprintf('\n%-12s | %-20s | %-20s\n','feature','Xbar (syntactic)','X (full)');
fprintf('%s\n', repmat('-',1,58));

res = struct('name',{},'type',{},'bar_mean',{},'bar_sem',{},'full_mean',{},'full_sem',{});
for f = 1:size(feat,1)
    name = feat{f,1}; ttype = feat{f,2}; mask = feat{f,3}(:); Y = feat{f,4};
    keep = mask & finE(Xbar) & finE(X);
    if strcmp(ttype,'reg'), keep = keep & all(isfinite(Y),2);
    else,                   keep = keep & (Y ~= "" & ~ismissing(Y)); end
    Eb = Xbar(keep,:); Ef = X(keep,:); Yk = Y(keep,:);

    sb = decode(Eb, Yk, ttype, lambdas, K);
    sf = decode(Ef, Yk, ttype, lambdas, K);
    res(end+1) = struct('name',name,'type',ttype, ...
        'bar_mean',mean(sb),'bar_sem',std(sb)/sqrt(K), ...
        'full_mean',mean(sf),'full_sem',std(sf)/sqrt(K)); %#ok<AGROW>
    fprintf('%-12s | %6.3f +/- %5.3f      | %6.3f +/- %5.3f     (n=%d, %s)\n', ...
        name, mean(sb),std(sb)/sqrt(K), mean(sf),std(sf)/sqrt(K), sum(keep), ttype);
end

plot_figure3(res, isSyn(1:numel(res)));

% =============================================================================
function scores = decode(E, Y, ttype, lambdas, K)
% 10-fold ridge decoding. reg -> R^2 (uniform avg over targets);
% clf -> adjusted balanced accuracy (chance removed -> 0).
n = size(E,1);
folds = kfold_contiguous(n, K);
isClf = strcmp(ttype,'clf');
if isClf
    classes = unique(Y,'stable'); Ynum = zeros(n,1);
    for c = 1:numel(classes), Ynum(Y==classes(c)) = c; end
end
scores = zeros(1,K);
for k = 1:K
    te = folds{k}; tr = setdiff((1:n)', te);
    mu = mean(E(tr,:),1); sd = std(E(tr,:),0,1); sd(sd==0) = 1;
    Etr = (E(tr,:)-mu)./sd;  Ete = (E(te,:)-mu)./sd;
    if isClf
        C = numel(classes); Ytr = -ones(numel(tr),C);
        for c = 1:C, Ytr(Ynum(tr)==c, c) = 1; end
    else
        Ytr = Y(tr,:);
    end
    ybar = mean(Ytr,1); Ytc = Ytr - ybar;
    [U,Sig,V] = svd(Etr,'econ'); s = diag(Sig); s2 = s.^2; UtY = U'*Ytc;
    ntr = numel(tr); bestL = lambdas(1); bestGCV = inf;
    for lam = lambdas
        filt = s2./(s2+lam); dof = sum(filt);
        Rres = Ytc - U*(filt.*UtY);
        gcv  = sum(Rres(:).^2) / (ntr - dof)^2;
        if gcv < bestGCV, bestGCV = gcv; bestL = lam; end
    end
    W = V*((s./(s2+bestL)).*UtY);
    Yhat = Ete*W + ybar;
    if isClf
        [~,pred] = max(Yhat,[],2);
        scores(k) = adj_balanced_accuracy(Ynum(te), pred);
    else
        scores(k) = r2_uniform(Y(te,:), Yhat);
    end
end
end
% =============================================================================
function folds = kfold_contiguous(n, K)
sizes = repmat(floor(n/K),1,K); sizes(1:mod(n,K)) = sizes(1:mod(n,K)) + 1;
folds = cell(1,K); e = 0;
for k = 1:K, s = e+1; e = e+sizes(k); folds{k} = (s:e)'; end
end
function r2 = r2_uniform(Ytrue, Yhat)
mu = mean(Ytrue,1);
ss_res = sum((Ytrue-Yhat).^2, 1);
ss_tot = sum((Ytrue-mu).^2, 1); ss_tot(ss_tot==0) = eps;
r2 = mean(1 - ss_res./ss_tot);
end
function a = adj_balanced_accuracy(ytrue, ypred)
cls = unique(ytrue); rec = zeros(numel(cls),1);
for i = 1:numel(cls), m = ytrue==cls(i); rec(i) = mean(ypred(m)==cls(i)); end
bal = mean(rec); chance = 1/numel(cls); a = (bal - chance)/(1 - chance);
end
% =============================================================================
function plot_figure3(res, isSyn)
names = {res.name};
barm  = [res.bar_mean];  bars  = [res.bar_sem];
fullm = [res.full_mean]; fulls = [res.full_sem];
ng = numel(res);
figure('Color','w','Position',[100 100 640 380]); hold on;
xc = 1:ng; w = 0.38;
b1 = bar(xc-w/2, fullm, w, 'FaceColor',[.7 .7 .7], 'EdgeColor','none');
b2 = bar(xc+w/2, barm,  w, 'FaceColor',[.85 .1 .1],'EdgeColor','none');
errorbar(xc-w/2, fullm, fulls, 'k','linestyle','none','CapSize',4);
errorbar(xc+w/2, barm,  bars,  'k','linestyle','none','CapSize',4);
yl = ylim; yl(1) = min(0, yl(1)); ylim(yl); plot(xlim,[0 0],'k-');
set(gca,'XTick',xc,'XTickLabel',names,'TickLabelInterpreter','none','box','off');
ylabel('Decoding performance  (R^2 / adj. balanced acc.)');
legend([b2 b1],{'Xbar (syntactic embedding)','X (full GPT-2)'},'Location','best','box','off');
title('Figure 3 replication: information encoded in Xbar vs X');
for i = 1:ng
    if strcmp(res(i).type,'clf')
        text(xc(i), max(fullm(i),barm(i))+0.03,'*','HorizontalAlignment','center','FontSize',14);
    end
end
if any(~isSyn)
    text(mean(xc(~isSyn)), yl(2)*0.97,'semantic', 'HorizontalAlignment','center','Color',[.3 .3 .3]);
    text(mean(xc(isSyn)),  yl(2)*0.97,'syntactic','HorizontalAlignment','center','Color',[.3 .3 .3]);
end
hold off; saveas(gcf,'figure3_replication.png');
fprintf('\n[plot] saved figure3_replication.png\n');
end