clear; close all;

datapath = fullfile(pwd,'npy_csv');

% --- embeddings (rows aligned to word_meta.csv) ---
orig9 = readmatrix(fullfile(datapath,'word_original.csv'));         % gpt2-large layer 36
orig0 = readmatrix(fullfile(datapath,'word_original_layer0.csv'));  % gpt2-large layer 0
syn9  = readmatrix(fullfile(datapath,'word_syntax.csv'));           % syntactic emb, layer 36
syn0  = readmatrix(fullfile(datapath,'word_syntax_layer0.csv'));    % syntactic emb, layer 0

% --- metadata ---
meta = readtable(fullfile(datapath,'word_meta.csv'), ...
                 'TextType','string','Delimiter',',');

assert(all(height(meta) == [size(orig9,1) size(orig0,1) size(syn9,1) size(syn0,1)]), ...
       'row count mismatch between meta and embeddings');

% --- semantic residual = full - syntactic, per layer ---
sem9 = orig9 - syn9;
sem0 = orig0 - syn0;

% --- keep non-punctuation ---
keep = meta.pos ~= "PUNCT";

writematrix(orig9(keep,:), fullfile(datapath,'word_original.csv'));
writematrix(orig0(keep,:), fullfile(datapath,'word_original_layer0.csv'));
writematrix(syn9(keep,:),  fullfile(datapath,'word_syntax.csv'));
writematrix(syn0(keep,:),  fullfile(datapath,'word_syntax_layer0.csv'));
writematrix(sem9(keep,:),  fullfile(datapath,'word_semantic.csv'));
writematrix(sem0(keep,:),  fullfile(datapath,'word_semantic_layer0.csv'));
writetable(meta(keep,:),   fullfile(datapath,'word_meta.csv'));

fprintf('kept %d / %d words (%d PUNCT removed)\n', ...
        nnz(keep), numel(keep), nnz(~keep));